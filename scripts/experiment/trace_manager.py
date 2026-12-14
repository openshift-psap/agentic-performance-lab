"""Corpus preparation, trace Jobs, and trace collection."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trace_replay_sim.audit_corpus import classify_session as audit_replay_session
from trace_replay_sim.agent_telemetry import (
    AgentTelemetryError,
    load_driver_replay_run_key,
)
from trace_replay_sim.collect import collect as collect_prometheus
from trace_replay_sim.collect import skipped_report as skipped_prometheus_report
from trace_replay_sim.collect import write_report as write_prometheus_report
from trace_replay_sim.jaeger_export import export as export_jaeger
from trace_replay_sim.measurement_tables import write_backend_calls
from trace_replay_sim.per_turn_analysis import analyze as analyze_per_turn
from trace_replay_sim.profiler_v2 import profile as profile_v2
from trace_replay_sim.swe_manifest import (
    SweManifestError,
    SweTask,
    validate_swe_sessions,
)
from trace_replay_sim.workloads import (
    WORKLOADS,
    classify_session,
    select_tool_rich_sessions,
    split_corpus,
)

from .cleanup import cleanup_trace_resources, driver_token_secret_name
from .attach import TokenSecret
from .agent_telemetry_collection import collect_agent_telemetry
from .config import (
    LOG,
    RESOURCE_PREFIX,
    RESULT_POLL_INTERVAL_SECONDS,
    log_phase,
    safe_name,
)
from .kubernetes import Cluster
from .lifecycle import annotate_first_action, classify, render
from .metrics import (
    _collect_backend_events,
    _start_cgroup_sampler,
    _stop_cgroup_samplers,
)
from .sandbox_evidence import collect_facts
from .sandbox_probe import PodListingCache, SandboxWatcher
from .trace_telemetry import (
    conversational_trace,
    first_openshell_action_ms,
    has_session,
    load_traces,
    rewrite_filtered_jaeger,
)
from .validation import validate_collected_trace


def _swe_command_map(session: dict[str, Any]) -> dict[str, list[str]]:
    """Index recorded bash commands to prepared scripts for the SSH boundary."""
    mapping: dict[str, list[str]] = {}
    for turn in session.get("turns") or []:
        for tool in turn.get("tool_calls") or []:
            original = tool.get("swe_original_command")
            mapped = tool.get("mapped_command")
            if not isinstance(original, str) or not original:
                continue
            if (
                not isinstance(mapped, list)
                or len(mapped) != 2
                or mapped[0] != "python3"
            ):
                raise ValueError(
                    "SWE original command has no prepared execution script"
                )
            script = str(mapped[1])
            if not re.fullmatch(
                r"/tmp/trace-replay-tool-calls/[0-9]{4}-[0-9]{3}\.py", script
            ):
                raise ValueError(f"invalid SWE execution script: {script}")
            digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
            mapping.setdefault(digest, []).append(script)
    return mapping


def _appworld_command(
    session_id: str,
    turn: int,
    call: int,
    name: str,
    arguments: dict[str, Any],
    endpoint: str,
) -> list[str]:
    payload = base64.b64encode(
        json.dumps(
            {
                "session_id": session_id,
                "turn": turn,
                "call": call,
                "tool": name,
                "arguments": arguments,
            },
            separators=(",", ":"),
        ).encode()
    ).decode()
    endpoint_literal = json.dumps(endpoint)
    # Keep the executable command below OpenClaw/OpenShell's remote-command
    # limit.  The former shell/base64 pipeline expanded larger AppWorld calls
    # beyond the transport boundary and returned before reaching the backend.
    # A direct Python argv avoids that extra shell layer while retaining a
    # quote-safe base64 payload.
    code = (
        "import base64 as b,json as j,os,urllib.request as u;"
        f'p=j.loads(b.b64decode("{payload}"));'
        "p['trace_id']=os.environ.get('TRACE_REPLAY_TRACE_ID','');"
        "p['run_key']=os.environ.get('TRACE_REPLAY_RUN_KEY','');p=j.dumps(p).encode();"
        f'r=u.Request({endpoint_literal},p,{{"Content-Type":"application/json"}});'
        "x=j.loads(u.urlopen(r,timeout=180).read());"
        'v=x.get("result",x.get("error",x));'
        'print(v if isinstance(v,str) else j.dumps(v),end="")'
    )
    return ["python3", "-c", code]


def prepare_appworld_corpus(
    source: Path,
    out: Path,
    endpoint: str,
    task_map: Path,
) -> Path:
    """Create a trace corpus whose AppWorld tools call the stateful adapter."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    mapping = json.loads(task_map.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise RuntimeError(f"AppWorld task map is empty: {task_map}")
    mapped = 0
    for session in payload.get("sessions") or []:
        session_id = str(session.get("session_id") or "")
        if session_id not in mapping:
            raise RuntimeError(
                f"AppWorld task map has no entry for replay session {session_id}; "
                f"use a corpus with a validated mapping or rebuild {task_map}"
            )
        for turn in session.get("turns") or []:
            for call_index, tool in enumerate(turn.get("tool_calls") or []):
                name = str(tool.get("name") or "")
                if name.startswith("mcp__environment__"):
                    tool["mapped_command"] = _appworld_command(
                        session_id,
                        int(turn.get("index", 0)),
                        call_index,
                        name,
                        dict(tool.get("arguments") or {}),
                        endpoint,
                    )
                    mapped += 1
    if mapped == 0:
        raise RuntimeError(
            f"--appworld requested but corpus contains no mcp__environment__ tool calls: {source}"
        )
    payload["tool_backend"] = "appworld"
    payload["appworld_endpoint"] = endpoint
    payload["appworld_task_map_sha256"] = hashlib.sha256(
        task_map.read_bytes()
    ).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_phase(
        f"corpus: prepared AppWorld-backed replay with {mapped} mapped tool calls"
    )
    return out


def _workload_command(
    session_id: str,
    workload: str,
    benchmark: str,
    turn: int,
    call: int,
    name: str,
    arguments: dict[str, Any],
    endpoint: str,
    recorded_result_bytes: int | None = None,
) -> list[str]:
    """Build a sandbox command for a workload-specific internal API.

    The backend receives the original tool identity and redacted arguments;
    it owns the domain state and returns the tool result.  No recorded result
    is embedded in the command, so a successful run proves that the selected
    backend, rather than the LLM simulator, produced the tool response.
    """
    request = {
        "session_id": session_id,
        "workload": workload,
        "benchmark": benchmark,
        "turn": turn,
        "call": call,
        "tool": name,
        "arguments": arguments,
    }
    if recorded_result_bytes is not None and (
        workload == "customer_support_ops"
        or (
            workload == "research_deep_search"
            and (
                name.endswith("__search")
                or name.endswith("__get_document")
                or name.endswith("__submit")
            )
        )
    ):
        request["recorded_result_bytes"] = recorded_result_bytes
    payload = base64.b64encode(
        json.dumps(request, separators=(",", ":")).encode()
    ).decode()
    endpoint_literal = json.dumps(endpoint.rstrip("/"))
    code = (
        "import base64,json,os,sys,urllib.request,urllib.error;"
        f"p=json.loads(base64.b64decode('{payload}'));"
        "p['trace_id']=os.environ.get('TRACE_REPLAY_TRACE_ID','');"
        "p['run_key']=os.environ.get('TRACE_REPLAY_RUN_KEY','');"
        f"r=urllib.request.Request(os.environ.get('WORKLOAD_BACKEND_URL',{endpoint_literal})+'/execute',"
        "data=json.dumps(p).encode(),headers={'Content-Type':'application/json'});"
        "\ntry:\n response=json.loads(urllib.request.urlopen(r,timeout=180).read())"
        "\nexcept urllib.error.HTTPError as e:\n"
        " raw=e.read().decode('utf-8','replace')\n"
        " try: response=json.loads(raw)\n"
        " except Exception: response={'ok':False,'error':f'HTTP {e.code}: {raw}'}"
        "\nexcept urllib.error.URLError as e:\n"
        " print(f'workload backend transport error: {e}',file=sys.stderr); raise SystemExit(75)"
        "\nexcept Exception as e:\n"
        " print(f'workload backend request error: {e}',file=sys.stderr); raise SystemExit(75)"
        "\nif not response.get('ok',True):\n"
        " print(response.get('error',response),file=sys.stderr); raise SystemExit(2)"
        "\nvalue=response.get('result',response.get('error',response))\n"
        "print(value if isinstance(value,str) else json.dumps(value),end='')"
    )
    return ["python3", "-c", code]


def _swe_sandbox_command(
    session_id: str,
    workload: str,
    benchmark: str,
    turn: int,
    call: int,
    name: str,
    arguments: dict[str, Any],
    endpoint: str,
    task: SweTask,
    tool_cpu_ids: tuple[int, ...] = (),
    tool_cgroup_quota: str = "",
    run_key: str = "",
    locale_override: str = "",
    recorded_temp_paths: tuple[str, ...] = (),
) -> list[str]:
    """Execute the recorded SWE command in an OpenShell sandbox with a staged checkout.

    The backend remains the audit/state boundary, but the repository command
    itself runs in OpenShell.  This prevents the benchmark service from
    pretending that a command changed a repository when it did not.  The
    command runs with the task image's interpreter and its staged compiled
    extensions, so imports and the Python version match the recording.
    """
    payload = base64.b64encode(
        json.dumps(
            {
                "session_id": session_id,
                "workload": workload,
                "benchmark": benchmark,
                "turn": turn,
                "call": call,
                "tool": name,
                "arguments": arguments,
                "swe_task": task.public_dict(),
                "tool_cpu_ids": list(tool_cpu_ids),
                "tool_cgroup_quota": tool_cgroup_quota,
                "run_key": run_key,
                "locale_override": locale_override,
                "recorded_temp_paths": list(recorded_temp_paths),
            },
            separators=(",", ":"),
        ).encode()
    ).decode()
    endpoint_literal = json.dumps(endpoint.rstrip("/"))
    code = (
        "import base64,glob,json,os,re,resource,shlex,subprocess,sys,time,urllib.request,urllib.error;"
        f"p=json.loads(base64.b64decode('{payload}'));"
        "p['trace_id']=os.environ.get('TRACE_REPLAY_TRACE_ID','');"
        "p['run_key']=os.environ.get('TRACE_REPLAY_RUN_KEY') or p.get('run_key','');"
        "a=p.get('arguments') or {};task=p.get('swe_task') or {};tool_name=str(p.get('tool') or '');"
        "command=str(a.get('command') or a.get('cmd') or '');"
        "repo_root='/sandbox/.openshell/workspace'\n"
        "try:\n os.symlink(repo_root,'/testbed')\nexcept FileExistsError:\n pass\nexcept OSError:\n pass\n"
        "repo_root='/sandbox/.openshell/workspace';cwd=repo_root;"
        "os.environ['GIT_CONFIG_COUNT']='1';os.environ['GIT_CONFIG_KEY_0']='safe.directory';os.environ['GIT_CONFIG_VALUE_0']=repo_root;"
        "result={};verified_base_commit='';"
        "\ntry:\n"
        " if not os.path.isdir(repo_root) or not task.get('base_commit'):\n  raise RuntimeError('SWE workspace does not provide the staged /testbed repository')\n"
        " head=subprocess.run(['git','-C',cwd,'rev-parse','HEAD'],capture_output=True,text=True,timeout=20,check=False)\n"
        " if head.returncode != 0 or head.stdout.strip() != str(task.get('base_commit')):\n  raise RuntimeError('SWE staged repository commit mismatch: expected '+str(task.get('base_commit'))+' observed '+head.stdout.strip())\n"
        " verified_base_commit=head.stdout.strip()\n"
        " if command:\n"
        "  command=command.replace('/testbed',repo_root)\n"
        "  temp_map_path='/tmp/trace-replay-swe-temp-map-'+str(p.get('run_key') or '')+'.json'\n"
        "  try:\n   with open(temp_map_path,encoding='utf-8') as handle: temp_map=json.load(handle)\n"
        "  except (OSError,ValueError): temp_map={}\n"
        "  for recorded_path,actual_path in sorted(temp_map.items(),key=lambda item:-len(item[0])):\n"
        "   if os.path.isdir(actual_path): command=command.replace(recorded_path,actual_path)\n"
        "  with open('/tmp/trace-replay-swe-runtime.json',encoding='utf-8') as handle: runtime=json.load(handle)\n"
        "  if runtime.get('base_commit') != task.get('base_commit') or runtime.get('image') != task.get('image'):\n"
        "   raise RuntimeError('SWE task-image runtime does not match the selected task')\n"
        "  repo_src=os.path.join(repo_root,'src');repo_lib=os.path.join(repo_root,'lib')\n"
        "  runtime_path=runtime['path_prefix'];command='export PATH='+shlex.quote(runtime_path)+':$PATH; export PYTHONPATH='+shlex.quote(':'.join((repo_root,repo_src,repo_lib)))+':$PYTHONPATH; '+command\n"
        "  if p.get('locale_override') == 'C':\n"
        "   command='export LANG=C LC_ALL=C PYTHONCOERCECLOCALE=0 PYTHONUTF8=0; '+command\n"
        "  requested=set(int(cpu) for cpu in p.get('tool_cpu_ids') or [])\n"
        "  original=os.sched_getaffinity(0)\n"
        "  if requested and not requested.issubset(original):\n"
        "   raise RuntimeError('requested tool CPUs are outside sandbox effective affinity')\n"
        "  if requested: os.sched_setaffinity(0,requested)\n"
        "  effective=sorted(os.sched_getaffinity(0))\n"
        "  quota=str(p.get('tool_cgroup_quota') or '').strip()\n"
        "  cg_rel=''\n"
        "  try:\n"
        "   for cg_line in open('/proc/self/cgroup'):\n"
        "    cg_parts=cg_line.rstrip().split(':',2)\n"
        "    if len(cg_parts)==3 and cg_parts[1]=='': cg_rel=cg_parts[2]\n"
        "  except OSError: cg_rel=''\n"
        "  cg_dir=os.path.join('/sys/fs/cgroup',cg_rel.lstrip('/')) if cg_rel not in ('','/') else '/sys/fs/cgroup'\n"
        "  def _cg_stat():\n"
        "   values={}\n"
        "   try:\n"
        "    for cg_line in open(os.path.join(cg_dir,'cpu.stat')):\n"
        "     cg_parts=cg_line.split()\n"
        "     if len(cg_parts)>=2:\n"
        "      try: values[cg_parts[0]]=int(cg_parts[1])\n"
        "      except ValueError: pass\n"
        "   except OSError: pass\n"
        "   for cg_kind in ('some','full'):\n"
        "    try:\n"
        "     for cg_line in open(os.path.join(cg_dir,'cpu.pressure')):\n"
        "      cg_parts=cg_line.split()\n"
        "      if cg_parts and cg_parts[0]==cg_kind:\n"
        "       for cg_token in cg_parts[1:]:\n"
        "        cg_key,_,cg_value=cg_token.partition('=')\n"
        "        if cg_value:\n"
        "         try: values['pressure_'+cg_kind+'_'+cg_key]=float(cg_value)\n"
        "         except ValueError: pass\n"
        "    except OSError: pass\n"
        "   return values\n"
        # Projected processes in the sandbox usually run as a non-root SSH
        # user, so they cannot read the pod cgroup even when root can.  The
        # sandbox CPU limit is applied at pod creation and verified by the
        # root-owned sampler, not from inside the tool process.
        "  quota_original=None;quota_applied=None\n"
        "  before_cg=_cg_stat()\n"
        "  try:\n"
        "   before=resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "   started_epoch_ns=time.time_ns();started_ns=time.monotonic_ns()\n"
        "   completed=subprocess.run(['bash','-lc',command],cwd=cwd,capture_output=True,text=True,timeout=180,check=False)\n"
        "   command_output=completed.stdout+completed.stderr\n"
        "   recorded_paths=list(dict.fromkeys(p.get('recorded_temp_paths') or []))\n"
        "   actual_paths=list(dict.fromkeys(re.findall(r'/tmp/tmp[A-Za-z0-9_-]+',command_output)))\n"
        "   if completed.returncode == 0 and len(recorded_paths) == len(actual_paths) == 1 and os.path.isdir(actual_paths[0]):\n"
        "    temp_map[recorded_paths[0]]=actual_paths[0]\n"
        "    with open(temp_map_path,'w',encoding='utf-8') as handle: json.dump(temp_map,handle)\n"
        "   for recorded_path,actual_path in temp_map.items(): command_output=command_output.replace(actual_path,recorded_path)\n"
        "   ended_ns=time.monotonic_ns();ended_epoch_ns=time.time_ns()\n"
        "   after=resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "  finally:\n"
        "   after_cg=_cg_stat()\n"
        "   if requested: os.sched_setaffinity(0,original)\n"
        "  def _cg_delta(key):\n"
        "   if key in before_cg and key in after_cg: return after_cg[key]-before_cg[key]\n"
        "   return None\n"
        "  result={'output':command_output[-64000:],'returncode':completed.returncode,'operation':'command',"
        "'command_started_epoch_ns':started_epoch_ns,'command_ended_epoch_ns':ended_epoch_ns,"
        "'command_wall_ns':ended_ns-started_ns,'command_user_cpu_us':round((after.ru_utime-before.ru_utime)*1000000),"
        "'command_system_cpu_us':round((after.ru_stime-before.ru_stime)*1000000),"
        "'command_voluntary_context_switches':after.ru_nvcsw-before.ru_nvcsw,"
        "'command_involuntary_context_switches':after.ru_nivcsw-before.ru_nivcsw,"
        "'command_minor_faults':after.ru_minflt-before.ru_minflt,"
        "'command_major_faults':after.ru_majflt-before.ru_majflt,"
        "'command_effective_cpu_ids':effective,'command_requested_cpu_ids':sorted(requested),"
        "'command_cgroup_quota_requested':quota,'command_cgroup_quota_applied':quota_applied,"
        "'command_cgroup_quota_original':quota_original,"
        "'command_cgroup_usage_usec':_cg_delta('usage_usec'),"
        "'command_cgroup_user_usec':_cg_delta('user_usec'),"
        "'command_cgroup_system_usec':_cg_delta('system_usec'),"
        "'command_cgroup_nr_throttled':_cg_delta('nr_throttled'),"
        "'command_cgroup_throttled_usec':_cg_delta('throttled_usec'),"
        "'command_cgroup_pressure_some_usec':_cg_delta('pressure_some_total'),"
        "'command_cgroup_pressure_full_usec':_cg_delta('pressure_full_total'),"
        "'command_cgroup_pressure_some_avg10':after_cg.get('pressure_some_avg10'),"
        "'command_cgroup_pressure_full_avg10':after_cg.get('pressure_full_avg10')}\n"
        " elif tool_name in ('Read','ReadMcpResourceTool'):\n  path=str(a.get('file_path') or a.get('path') or a.get('uri') or '')\n  path=path[7:] if path.startswith('file://') else path\n  path=path.replace('/testbed',repo_root,1)\n  if not (path == repo_root or path.startswith(repo_root+'/')):\n   raise RuntimeError('SWE read path is outside the staged repository')\n  with open(path,encoding='utf-8',errors='replace') as handle: result={'output':handle.read()[-64000:],'returncode':0,'operation':'read'}\n"
        " elif tool_name in ('Edit','Write'):\n  path=str(a.get('file_path') or a.get('path') or '')\n  path=path.replace('/testbed',repo_root,1)\n  if not (path == repo_root or path.startswith(repo_root+'/')):\n   raise RuntimeError('SWE write path is outside the staged repository')\n  if tool_name == 'Edit':\n   with open(path,encoding='utf-8') as handle: text=handle.read()\n   old=str(a.get('old_string') or ''); new=str(a.get('new_string') or '')\n   if not old or old not in text: raise RuntimeError('SWE edit target was not found')\n   with open(path,'w',encoding='utf-8') as handle: handle.write(text.replace(old,new,1))\n  else:\n   os.makedirs(os.path.dirname(path) or repo_root,exist_ok=True)\n   with open(path,'w',encoding='utf-8') as handle: handle.write(str(a.get('content') or ''))\n  result={'output':'repository file updated','returncode':0,'operation':'write'}\n"
        " elif tool_name in ('Grep','Glob'):\n  base=str(a.get('path') or '/testbed')\n  base=base.replace('/testbed',repo_root,1)\n  if not (base == repo_root or base.startswith(repo_root+'/')): raise RuntimeError('SWE search path is outside the staged repository')\n  if tool_name == 'Glob':\n   pattern=str(a.get('pattern') or '**/*'); result={'output':'\\n'.join(glob.glob(os.path.join(base,pattern),recursive=True))[-64000:],'returncode':0,'operation':'search'}\n  else:\n   pattern=str(a.get('pattern') or ''); found=subprocess.run(['grep','-R','-n','--',pattern,base],cwd=cwd,capture_output=True,text=True,timeout=60,check=False); result={'output':(found.stdout+found.stderr)[-64000:],'returncode':found.returncode,'operation':'search'}\n"
        " else:\n  result={'output':'control tool acknowledged after validating the real SWE repository','returncode':0,'operation':'control'}\n"
        " result.update({'repo_root':cwd,'base_commit':head.stdout.strip()})\n"
        "except subprocess.TimeoutExpired:\n result={'output':'command timed out after 180 seconds','returncode':124,'repo_root':cwd,'base_commit':verified_base_commit}\n"
        "except Exception as e:\n result={'output':str(e),'returncode':1,'repo_root':cwd if verified_base_commit else '','base_commit':verified_base_commit}\n"
        "p['execution_mode']='sandbox';p['sandbox_result']=result;"
        f"r=urllib.request.Request(os.environ.get('WORKLOAD_BACKEND_URL',{endpoint_literal})+'/execute',"
        "data=json.dumps(p).encode(),headers={'Content-Type':'application/json'});"
        "\ntry:\n response=json.loads(urllib.request.urlopen(r,timeout=180).read())\n"
        "except urllib.error.HTTPError as e:\n raw=e.read().decode('utf-8','replace');\n"
        " response={'ok':False,'error':f'HTTP {e.code}: {raw}'}\n"
        "except Exception as e:\n response={'ok':False,'error':str(e)}\n"
        "\nif not response.get('ok',True):\n print(response.get('error',response),file=sys.stderr); raise SystemExit(2)\n"
        "value=response.get('result',result);print(value if isinstance(value,str) else json.dumps(value),end='')"
    )
    return ["python3", "-c", code]


def prepare_workload_corpus(
    source: Path,
    out: Path,
    backends: dict[str, Any],
    swe_manifest: dict[str, SweTask] | None = None,
    selected_session_ids: set[str] | None = None,
    tool_cpu_ids: tuple[int, ...] = (),
    tool_cgroup_quota: str = "",
) -> Path:
    """Map selected trace tools to the resolved backend API boundaries."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    swe_run_key = hashlib.sha256(str(out.parent.resolve()).encode("utf-8")).hexdigest()[
        :32
    ]
    if selected_session_ids is not None:
        payload["sessions"] = [
            session
            for session in (payload.get("sessions") or [])
            if str(session.get("session_id") or "") in selected_session_ids
        ]
        if not payload["sessions"]:
            raise RuntimeError("selected workload corpus contains no sessions to map")
    if swe_manifest is not None:
        validate_swe_sessions(payload.get("sessions") or [], swe_manifest)
    mapped: dict[str, int] = {workload: 0 for workload in WORKLOADS}
    for session in payload.get("sessions") or []:
        session_id = str(session.get("session_id") or "")
        classification = classify_session(session)
        workload = str(session.get("workload") or classification["workload"])
        # The ingested full replay corpus is benchmark-labelled; preserve the
        # normalized workload metadata so downstream queueing and collection
        # use the same classification as split_corpus().
        session.setdefault("workload", workload)
        session.setdefault(
            "workload_profile",
            str(session.get("benchmark") or classification["profile"]),
        )
        if workload == "software_engineering_qa":
            if swe_manifest is None or session_id not in swe_manifest:
                raise SweManifestError(
                    f"SWE trace has no real repository mapping: {session_id}"
                )
            session["swe_task"] = swe_manifest[session_id].public_dict()
        # Reproduce the command locale when the recorded trajectory explicitly
        # reports it. Django's PostgreSQL shell test depends on this setting.
        locale_override = (
            "C"
            if any(
                "Locale encoding: ANSI_X3.4-1968"
                in str(tool.get("recorded_result") or "")
                or "UnicodeEncodeError: 'ascii' codec"
                in str(tool.get("recorded_result") or "")
                for turn in session.get("turns") or []
                for tool in turn.get("tool_calls") or []
            )
            else ""
        )
        spec = backends.get(workload)
        if spec is None:
            continue
        benchmark = str(session.get("benchmark") or spec.benchmark)
        for turn in session.get("turns") or []:
            for call_index, tool in enumerate(turn.get("tool_calls") or []):
                name = str(tool.get("name") or "")
                if workload == "personal_assistant" and name.startswith(
                    "mcp__environment__"
                ):
                    tool["mapped_command"] = _appworld_command(
                        session_id,
                        int(turn.get("index", 0)),
                        call_index,
                        name,
                        dict(tool.get("arguments") or {}),
                        spec.base_url + "/execute",
                    )
                    mapped[workload] += 1
                elif workload == "software_engineering_qa":
                    arguments = dict(tool.get("arguments") or {})
                    recorded_command = str(
                        arguments.get("command") or arguments.get("cmd") or ""
                    )
                    if name in {"mcp__environment__bash", "bash"} and recorded_command:
                        # OpenClaw sees the recorded shell command. The SSH
                        # adapter selects the prepared execution script later.
                        tool["swe_original_command"] = recorded_command
                    full_command = _swe_sandbox_command(
                        session_id,
                        workload,
                        benchmark,
                        int(turn.get("index", 0)),
                        call_index,
                        name,
                        arguments,
                        spec.base_url,
                        swe_manifest[session_id],
                        tool_cpu_ids,
                        tool_cgroup_quota,
                        swe_run_key,
                        locale_override,
                        tuple(
                            dict.fromkeys(
                                re.findall(
                                    r"/tmp/tmp[A-Za-z0-9_-]+",
                                    str(tool.get("recorded_result") or ""),
                                )
                            )
                        ),
                    )
                    script_name = f"{int(turn.get('index', 0)):04d}-{call_index:03d}.py"
                    script_dir = (
                        out.parent
                        / "swe-tool-scripts"
                        / hashlib.sha256(session_id.encode()).hexdigest()[:16]
                    )
                    script_dir.mkdir(parents=True, exist_ok=True)
                    (script_dir / script_name).write_text(
                        full_command[2] + "\n", encoding="utf-8"
                    )
                    tool["mapped_command"] = [
                        "python3",
                        f"/tmp/trace-replay-tool-calls/{script_name}",
                    ]
                    mapped[workload] += 1
                elif workload != "personal_assistant":
                    arguments = dict(tool.get("arguments") or {})
                    tool["mapped_command"] = _workload_command(
                        session_id,
                        workload,
                        benchmark,
                        int(turn.get("index", 0)),
                        call_index,
                        name,
                        arguments,
                        spec.base_url,
                        len(tool["recorded_result"].encode("utf-8"))
                        if isinstance(tool.get("recorded_result"), str)
                        else None,
                    )
                    mapped[workload] += 1
    present_workloads = {
        str(session.get("workload") or classify_session(session)["workload"])
        for session in payload.get("sessions") or []
    }
    recorded_calls: dict[str, int] = {}
    for session in payload.get("sessions") or []:
        workload = str(session.get("workload") or classify_session(session)["workload"])
        recorded_calls[workload] = recorded_calls.get(workload, 0) + sum(
            len(turn.get("tool_calls") or []) for turn in session.get("turns") or []
        )
    # A workload whose selected sessions genuinely record zero tool calls
    # (a conversational-only retry selection) correctly maps zero calls; only
    # a silent mapping drop -- recorded calls exist but none mapped -- fails.
    if any(
        mapped.get(workload, 0) == 0 and recorded_calls.get(workload, 0) > 0
        for workload in present_workloads
    ):
        missing = ", ".join(
            f"{workload}={mapped.get(workload, 0)}"
            for workload in sorted(present_workloads)
        )
        raise RuntimeError(
            f"backend mapping produced no calls for one or more workloads: {missing}"
        )
    payload["tool_backend"] = "workload-specific"
    payload["backend_mapping_counts"] = mapped
    payload["backend_fidelity"] = {
        "software_engineering_qa": "real OpenShell commands against the pinned checkout in the task image",
        "personal_assistant": "stateful AppWorld API execution",
        "research_deep_search": (
            "BrowseComp-Plus BM25 retrieval over the configured local index; model continuations remain recorded"
            if backends.get("research_deep_search")
            and backends["research_deep_search"].research_mode == "browsecompplus"
            else "local generated responses with recorded byte lengths where available; no live document service"
        ),
        "customer_support_ops": "local generated responses with recorded byte lengths where available; no live support service",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    payload_rows = []
    for session in payload.get("sessions") or []:
        workload = str(session.get("workload") or "")
        for turn in session.get("turns") or []:
            for call_index, tool in enumerate(turn.get("tool_calls") or []):
                command = tool.get("mapped_command") or []
                original_bytes = len(
                    json.dumps(
                        tool.get("arguments") or {}, separators=(",", ":")
                    ).encode("utf-8")
                )
                mapped_bytes = len(
                    json.dumps(
                        {"command": shlex.join([str(part) for part in command])}
                    ).encode("utf-8")
                )
                payload_rows.append(
                    {
                        "session_id": session.get("session_id"),
                        "workload": workload,
                        "turn": turn.get("index"),
                        "call": call_index,
                        "recorded_args_bytes": original_bytes,
                        "mapped_args_bytes_before_trace_headers": mapped_bytes,
                        "recorded_result_bytes": (
                            len(tool["recorded_result"].encode("utf-8"))
                            if isinstance(tool.get("recorded_result"), str)
                            else None
                        ),
                        "recorded_output_tokens_for_turn": turn.get("output_tokens"),
                        "recorded_args_four_char_fragments": (original_bytes + 3) // 4,
                        "mapped_args_four_char_fragments": (mapped_bytes + 3) // 4,
                        "ratio": round(mapped_bytes / max(1, original_bytes), 3),
                    }
                )
    (out.parent / "tool_payload_fidelity.json").write_text(
        json.dumps(
            {
                "schema": "agentic.trace-replay.tool-payload-fidelity.v1",
                "scope": "arguments only; mapped byte count excludes trace/run environment headers",
                "calls": payload_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_phase(f"corpus: mapped workload tool calls through internal APIs ({mapped})")
    return out


def _require_client_boundaries(queue: list[dict[str, Any]]) -> None:
    """Refuse sessions whose mid-session user messages were never recorded.

    A turn that ends without a tool call hands control back to the user.  If
    the corpus has no client boundary there, replaying it as one request would
    stop at that turn and silently drop the rest of the conversation.
    """
    missing: list[str] = []
    for item in queue:
        session = item["session"]
        turns = session.get("turns") or []
        needs_boundaries = any(not turn.get("tool_calls") for turn in turns[:-1])
        if needs_boundaries and not session.get("client_events"):
            missing.append(str(session.get("session_id") or "?"))
    if missing:
        raise RuntimeError(
            "corpus sessions contain mid-session user messages but no client_events "
            "(rebuild the corpus with `trace-replay-sim ingest`): "
            + ", ".join(missing[:5])
        )


def build_queue(
    source: Path,
    out: Path,
    per_workload: int | dict[str, int],
    session_id: str | None = None,
    session_ids: set[str] | None = None,
    max_traces: int | None = None,
    workload_offset: int = 0,
) -> list[dict[str, Any]]:
    partition = out / "workloads"
    # Split the complete corpus before selecting tool-rich sessions. Capping
    # here would bias workloads whose first sessions are conversational
    # no-ops, even when later sessions contain the required tool cycles.
    split_corpus(source, partition, limit_per_workload=None)
    workload_queues: dict[str, list[dict[str, Any]]] = {}
    for workload in WORKLOADS:
        workload_path = partition / f"{workload}.json"
        if not workload_path.exists():
            continue
        payload = json.loads(workload_path.read_text(encoding="utf-8"))
        limit = (
            per_workload.get(workload, 0)
            if isinstance(per_workload, dict)
            else per_workload
        )
        if limit < 1 and not (session_id or session_ids):
            # Zero-count workloads are not part of the run; explicit session
            # selection remains authoritative for the workloads it names.
            continue
        # The benchmark is explicitly a multi-turn/tool-calling benchmark.
        # Exclude recorded conversational sessions with no tool calls before
        # applying the offset/limit; otherwise a workload can silently yield
        # a one-turn no-op and invalidate the profiler tables.
        tool_rich_sessions = [
            session
            for session in payload["sessions"]
            if any(turn.get("tool_calls") for turn in session.get("turns") or [])
        ]
        if session_id or session_ids:
            # Explicit operator selection is authoritative: conversational
            # (tool-less) sessions stay eligible when their IDs are listed.
            # The tool-rich filter still guards every automatic selection.
            sessions = list(payload["sessions"])
        else:
            # Select after tool filtering and balance benchmark profiles. This
            # keeps customer_support_ops from becoming airline-only merely
            # because tau2 airline rows happen to come first in the corpus.
            sessions = select_tool_rich_sessions(
                tool_rich_sessions[workload_offset:],
                limit,
            )
        for index, session in enumerate(sessions, start=workload_offset):
            if session_id and str(session.get("session_id")) != session_id:
                continue
            if session_ids and str(session.get("session_id")) not in session_ids:
                continue
            workload_queues.setdefault(workload, []).append(
                {"workload": workload, "index": index, "session": session}
            )
    # Interleave workloads instead of admitting every long SWE trace first.
    # This balances backend pressure and prevents one workload from occupying
    # the complete active-controller window.
    queue: list[dict[str, Any]] = []
    while any(workload_queues.values()):
        for workload in WORKLOADS:
            items = workload_queues.get(workload) or []
            if items:
                queue.append(items.pop(0))
    queue = queue[:max_traces] if max_traces is not None else queue
    nested_sessions = [
        str(item["session"].get("session_id") or "")
        for item in queue
        if audit_replay_session(item["session"])["nested_or_subagent_tools"]
    ]
    if nested_sessions:
        raise RuntimeError(
            "nested/subagent trajectories require a graph-aware replay harness: "
            + ", ".join(nested_sessions[:10])
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "selected_trajectory_audit.json").write_text(
        json.dumps(
            {
                "schema": "agentic.trace-replay.selected-trajectory-audit.v1",
                "selected_sessions": len(queue),
                "sessions": [audit_replay_session(item["session"]) for item in queue],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _require_client_boundaries(queue)
    return queue


def create_trace_job(
    cluster: Cluster,
    item: dict[str, Any],
    agent: str,
    out: Path,
    system_ns: str,
    run_id: str,
    attempt: int = 0,
    *,
    allow_cross_node: bool = False,
    prewarm_requested: bool = True,
    warm_pool_slot: int | None = None,
    warm_pool_size: int = 0,
    agent_node: str | None = None,
    placement_node: str | None = None,
    prewarm_only: bool = False,
    user_key: str | None = None,
    client_gap_ms: float = 0.0,
    driver_url: str | None = None,
    driver_model: str | None = None,
    driver_token: str | None = None,
    driver_token_secret: TokenSecret | None = None,
    driver_harness: str | None = None,
) -> tuple[str, str, Path, str]:
    workload = safe_name(item["workload"])
    index = int(item["index"])
    trace_dir = out / f"{index:03d}-{item['session']['session_id']}__{workload}"
    # Preserve incomplete attempt evidence outside the active result tree.
    # Retrying in-place would mix old mock edges with the new attempt.
    if attempt > 0 and trace_dir.exists():
        failed_root = out.parent / "failed-attempts" / trace_dir.name
        failed_root.mkdir(parents=True, exist_ok=True)
        trace_dir.rename(failed_root / f"attempt-{attempt}-{time.time_ns()}")
    trace_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = trace_dir / "input_corpus.json"
    corpus_path.write_text(
        json.dumps(
            {"dataset": "Exgentic/agent-llm-traces", "sessions": [item["session"]]},
            indent=2,
        )
    )
    if prewarm_only:
        # Prewarm Jobs are short-lived control traffic; keep their resource
        # names well below Kubernetes' 63-character name/label limit even
        # when the workload name is long.
        cm = f"{RESOURCE_PREFIX}-swp-cm-{run_id}-{index:03d}"[:63].rstrip("-")
        job = f"{RESOURCE_PREFIX}-swp-{run_id}-{index:03d}"[:63].rstrip("-")
    else:
        cm = _trace_resource_name("corpus", run_id, workload, index, attempt)
        job = _trace_resource_name("trace", run_id, workload, index, attempt)
    cluster.upsert_owned_configmap(
        cluster.namespace,
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": cm,
                "labels": {
                    "managed-by": "trace-replay-experiment",
                    "component": "trace-corpus",
                    "run": f"{RESOURCE_PREFIX}-{run_id}",
                    "workload": workload,
                },
            },
            "data": {"replay.json": corpus_path.read_text(encoding="utf-8")},
        },
    )
    driver_args = [
        "--corpus",
        "/data/replay.json",
        "--out",
        "/results",
        "--layer",
        "shell",
        "--url",
        driver_url or f"http://{agent}.{cluster.namespace}.svc.cluster.local:18790",
        "--model",
        driver_model or "openclaw/perf_agent",
        "--timeout",
        "1800",
        "--stream",
    ]
    if driver_harness:
        driver_args.extend(["--harness", driver_harness])
    if item["session"].get("client_events"):
        # The driver only plays the user: one request per recorded client
        # message.  The harness owns the tool loop in between, so a model turn
        # without a tool call never truncates the rest of the conversation.
        driver_args.append("--client-turns")
        if client_gap_ms > 0:
            driver_args.extend(["--client-gap-ms", str(client_gap_ms)])
    if prewarm_requested:
        driver_args.append("--prewarm")
    if prewarm_only:
        driver_args.append("--prewarm-only")
    if user_key:
        driver_args.extend(["--user-key", user_key])
    driver_container: dict[str, Any] = {
        "name": "driver",
        "image": "python:3.12-slim",
        "command": ["python", "/app/driver.py"],
        # Drive only the user side of the recorded conversation while keeping
        # one harness session.  Traces with real user messages mid-session get
        # one request per client boundary (--client-turns); the harness owns
        # the tool loop, so the driver never sends a request per model turn.
        "args": driver_args,
        "volumeMounts": [
            {"name": "driver-app", "mountPath": "/app"},
            {"name": "corpus", "mountPath": "/data"},
            {"name": "results", "mountPath": "/results"},
        ],
        "resources": {
            "requests": {
                "cpu": "250m",
                "memory": "256Mi",
                "ephemeral-storage": "256Mi",
            },
            "limits": {
                "cpu": "1",
                "memory": "1Gi",
                "ephemeral-storage": "1Gi",
            },
        },
    }
    if driver_token and driver_token_secret:
        raise ValueError("choose a driver token or Secret reference")
    secret_name = driver_token_secret_name(job) if driver_token else ""
    token_env: dict[str, Any] = {"name": "OPENCLAW_TOKEN"}
    if driver_token_secret:
        token_env["valueFrom"] = {"secretKeyRef": {"name": driver_token_secret.name, "key": driver_token_secret.key}}
    elif secret_name:
        token_env["valueFrom"] = {"secretKeyRef": {"name": secret_name, "key": "token"}}
    else:
        token_env["value"] = "change-me-gateway-token"
    driver_container["env"] = [token_env]

    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "initContainers": [
            {
                "name": "init-driver",
                "image": "python:3.12-slim",
                "command": ["python", "-c"],
                "args": [
                    "import tarfile; tarfile.open('/bundle/source_bundle.tgz', 'r:gz').extractall('/app')"
                ],
                "volumeMounts": [
                    {"name": "source", "mountPath": "/bundle", "readOnly": True},
                    {"name": "driver-app", "mountPath": "/app"},
                ],
                "resources": {
                    "requests": {
                        "cpu": "100m",
                        "memory": "128Mi",
                        "ephemeral-storage": "128Mi",
                    },
                    "limits": {
                        "cpu": "500m",
                        "memory": "512Mi",
                        "ephemeral-storage": "512Mi",
                    },
                },
            }
        ],
        "containers": [
            driver_container,
            {
                # Keep the shared emptyDir mounted after the driver exits so the
                # collector can copy telemetry before the pod terminates.  The
                # controller acknowledges the copy by creating the marker below;
                # a fixed sleep is unsafe because a realistic multi-turn replay
                # can outlive the sleep and leave the collector unable to exec or
                # cp from a completed pod.
                "name": "result-hold",
                "image": "python:3.12-slim",
                "command": ["sh", "-c"],
                "args": [
                    "while [ ! -f /results/.trace-replay-collector-done ]; do sleep 1; done"
                ],
                "volumeMounts": [{"name": "results", "mountPath": "/results"}],
                "resources": {
                    "requests": {
                        "cpu": "25m",
                        "memory": "32Mi",
                        "ephemeral-storage": "32Mi",
                    },
                    "limits": {
                        "cpu": "100m",
                        "memory": "128Mi",
                        "ephemeral-storage": "128Mi",
                    },
                },
            },
        ],
        "volumes": [
            {
                "name": "source",
                "configMap": {"name": f"{RESOURCE_PREFIX}-experiment-driver"},
            },
            {"name": "driver-app", "emptyDir": {"sizeLimit": "128Mi"}},
            {"name": "corpus", "configMap": {"name": cm}},
            {"name": "results", "emptyDir": {"sizeLimit": "1Gi"}},
        ],
    }
    if prewarm_only:
        # The synthetic prewarm has no collector phase.  Let the Job finish
        # immediately after the driver exits so the controller can stage the
        # repository while the agent-scoped OpenShell sandbox remains alive.
        pod_spec["containers"] = [driver_container]
    if placement_node:
        # Trace/prewarm drivers and SWE staging use only ephemeral scratch
        # space and reach the agent over its Service.  Keep them off an
        # approved node currently under disk pressure without moving the
        # agent-scoped OpenShell sandbox itself.
        pod_spec["nodeSelector"] = {"kubernetes.io/hostname": placement_node}
    elif not allow_cross_node:
        pod_spec["nodeSelector"] = {
            "kubernetes.io/hostname": agent_node or cluster.node
        }
    trace_labels = {
        "app": "trace-replay-experiment",
        "component": "trace-job",
        "managed-by": "trace-replay-experiment",
        "run": f"{RESOURCE_PREFIX}-{run_id}",
        "workload": workload,
        "trace-replay-warm-pool": "true" if warm_pool_size else "false",
        "trace-replay-warm-pool-slot": str(warm_pool_slot or 0),
        "trace-replay-prewarm-requested": "true" if prewarm_requested else "false",
    }
    job_obj = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": job, "labels": trace_labels},
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 600,
            "template": {
                "metadata": {"labels": dict(trace_labels)},
                "spec": pod_spec,
            },
        },
    }
    try:
        if secret_name:
            cluster.upsert_owned_secret(
                cluster.namespace,
                {
                    "apiVersion": "v1", "kind": "Secret",
                    "metadata": {
                        "name": secret_name,
                        "labels": {"managed-by": "trace-replay-experiment", "run": trace_labels["run"]},
                    },
                    "type": "Opaque",
                    "data": {"token": base64.b64encode(driver_token.encode()).decode("ascii")},
                },
            )
        cluster.apply_json(job_obj)
    except Exception:
        cleanup_trace_resources(cluster, "", cm, secret_name)
        raise
    return job, cm, trace_dir, str(item["session"].get("session_id") or "")


def _trace_resource_name(
    kind: str, run_id: str, workload: str, index: int, attempt: int
) -> str:
    """Keep per-trace resource names within Kubernetes label limits."""
    prefix = f"{RESOURCE_PREFIX}-{run_id}-{kind}-"
    suffix = f"-{index:03d}" + (f"-r{attempt}" if attempt else "")
    workload_length = 63 - len(prefix) - len(suffix)
    if workload_length < 1:
        raise ValueError(
            "resource prefix and run ID leave no room for a trace workload name"
        )
    workload_part = workload[:workload_length].rstrip("-")
    if not workload_part:
        raise ValueError("trace workload name cannot be empty after truncation")
    return f"{prefix}{workload_part}{suffix}"


TRACE_RESULT_TIMEOUT_SECONDS = 7200
JAEGER_EXPORT_ATTEMPTS = 3
JAEGER_RETRY_DELAY_SECONDS = 5


def _gateway_target(cluster: Cluster, selector: str) -> tuple[str, str]:
    """Return the gateway pod name and node for this agent."""
    line = cluster.run(
        [
            "-n",
            cluster.namespace,
            "get",
            "pod",
            "-l",
            selector,
            "-o",
            "jsonpath={.items[0].metadata.name} {.items[0].spec.nodeName}",
        ]
    ).strip()
    pod, _, node = line.partition(" ")
    return pod, node


def _wait_for_results(cluster: Cluster, job: str) -> tuple[str, bool]:
    """Wait until the driver summary is written or the pod already finished."""
    deadline = time.monotonic() + TRACE_RESULT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        line = cluster.run(
            [
                "-n",
                cluster.namespace,
                "get",
                "pod",
                "-l",
                f"job-name={job}",
                "-o",
                "jsonpath={.items[0].metadata.name} {.items[0].status.phase}",
            ],
            check=False,
        ).strip()
        pod, _, phase = line.partition(" ")
        if pod:
            if phase in {"Failed", "Unknown"}:
                raise RuntimeError(
                    f"replay pod {pod} entered {phase} before writing results"
                )
            # A completed pod cannot be exec'd or copied from, so try the
            # result-copy recovery path instead of polling forever.
            if phase == "Succeeded":
                return pod, True
            ready = cluster.run(
                [
                    "-n",
                    cluster.namespace,
                    "exec",
                    "-c",
                    "result-hold",
                    pod,
                    "--",
                    "sh",
                    "-c",
                    "test -s /results/summary.json && echo ready",
                ],
                check=False,
            ).strip()
            if ready == "ready":
                return pod, False
        time.sleep(RESULT_POLL_INTERVAL_SECONDS)
    raise TimeoutError(f"timed out waiting for replay results from {job}")


def _copy_results(cluster: Cluster, trace_dir: Path, pod: str) -> Path:
    shell = trace_dir / "data/shell"
    shell.mkdir(parents=True, exist_ok=True)
    cluster.run(
        [
            "-n",
            cluster.namespace,
            "cp",
            "-c",
            "result-hold",
            f"{pod}:/results/.",
            str(shell),
        ]
    )
    if not (shell / "summary.json").is_file():
        raise RuntimeError(
            f"replay pod {pod} completed before result collection and "
            "no summary.json was copyable"
        )
    return shell


def _acknowledge_collection(cluster: Cluster, pod: str) -> None:
    cluster.run(
        [
            "-n",
            cluster.namespace,
            "exec",
            "-c",
            "result-hold",
            pod,
            "--",
            "sh",
            "-c",
            "touch /results/.trace-replay-collector-done",
        ]
    )


def _wait_for_job(cluster: Cluster, job: str) -> None:
    cluster.run(
        [
            "-n",
            cluster.namespace,
            "wait",
            "--for=condition=complete",
            f"job/{job}",
            f"--timeout={TRACE_RESULT_TIMEOUT_SECONDS}s",
        ]
    )


def _read_summary(shell: Path) -> dict[str, Any]:
    try:
        payload = json.loads((shell / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_lifecycle(shell: Path, lifecycle: dict[str, Any]) -> None:
    (shell / "sandbox_lifecycle.json").write_text(
        json.dumps(lifecycle, indent=2) + "\n", encoding="utf-8"
    )


def _read_mock_edges(
    cluster: Cluster,
    mock_deployment: str,
    session_id: str,
    lock: threading.Lock | None,
) -> str:
    """Read this session's edges, narrowing the transfer inside the container."""

    def read() -> str:
        narrowed = cluster.run(
            [
                "-n",
                cluster.namespace,
                "exec",
                f"deployment/{mock_deployment}",
                "-c",
                "mock-llm",
                "--",
                "sh",
                "-c",
                f"grep -F {shlex.quote(session_id)} /edges/mock_edges.jsonl",
            ],
            check=False,
        )
        if narrowed.strip():
            return narrowed
        return cluster.run(
            [
                "-n",
                cluster.namespace,
                "exec",
                f"deployment/{mock_deployment}",
                "-c",
                "mock-llm",
                "--",
                "cat",
                "/edges/mock_edges.jsonl",
            ],
            check=False,
        )

    # The recorder is shared by all traces. Serialize only this small read so
    # concurrent oc exec streams cannot race while the recorder is appending.
    if lock is None:
        return read()
    with lock:
        return read()


def _session_edges(
    mock_edges: str,
    session_id: str,
    trace_ids: set[str],
    run_key: str = "",
) -> list[str]:
    edges: list[str] = []
    for line in mock_edges.splitlines():
        try:
            edge = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            edge.get("session_id") == session_id
            and (
                str(edge.get("trace_id") or "") in trace_ids
                or bool(run_key and str(edge.get("replay_run_key") or "") == run_key)
            )
        ):
            edges.append(line)
    return edges


def _export_traces(
    *,
    traces: Path,
    start: float,
    end: float,
    jaeger: str,
    jaeger_supplier: Any | None,
    jaeger_io_lock: threading.Lock | None,
    session_id: str,
    otel_service: str,
) -> dict[str, Any]:
    # The worker nodes and the local Mac are not tightly clock-synchronized.
    # Query a bounded window around the client clock; filtering keeps only this
    # session's trace.
    start_dt = datetime.fromtimestamp(start - 5, timezone.utc)
    end_dt = datetime.fromtimestamp(end + 30, timezone.utc)
    export_summary: dict[str, Any] = {}
    for attempt in range(1, JAEGER_EXPORT_ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(JAEGER_RETRY_DELAY_SECONDS)

        def export_current() -> dict[str, Any]:
            current_jaeger = (
                jaeger_supplier() if jaeger_supplier is not None else jaeger
            )
            return export_jaeger(
                traces,
                start_dt,
                end_dt,
                jaeger_base=current_jaeger,
                service=otel_service,
            )

        # Jaeger export is the only serialized part of collection: holding the
        # lock prevents one worker from restarting the shared port-forward while
        # another queries it. Everything else stays concurrent.
        if jaeger_io_lock is None:
            export_summary = export_current()
        else:
            with jaeger_io_lock:
                export_summary = export_current()
        if export_summary.get("traces", 0):
            return export_summary
        LOG.warning(
            "Jaeger returned no traces yet; retry %d/%d for %s",
            attempt,
            JAEGER_EXPORT_ATTEMPTS,
            session_id,
        )
    raise RuntimeError(
        f"Jaeger returned no shell traces for session {session_id} "
        "after bounded retries"
    )


def collect_trace(
    cluster: Cluster,
    job: str,
    trace_dir: Path,
    session_id: str,
    start: float,
    system_ns: str,
    jaeger: str,
    agent: str,
    workspace: str,
    openshell_ns: str,
    backend: Any,
    mock_deployment: str,
    *,
    allow_cross_node: bool = False,
    prewarm_requested: bool = True,
    warm_pool_slot: int | None = None,
    warm_pool_size: int = 0,
    expected_node: str | None = None,
    jaeger_supplier: Any | None = None,
    jaeger_io_lock: threading.Lock | None = None,
    expected_cgroup_quota: str = "",
    pod_selector: str | None = None,
    gateway_container: str = "gateway",
    agent_component: str = "openclaw_gateway",
    agent_harness: str | None = None,
    agent_telemetry_file: str | None = None,
    otel_service: str = "openclaw-gateway-shell",
    pod_listing: PodListingCache | None = None,
    swe_staged_run_key: str = "",
) -> None:
    if agent_component not in {"openclaw_gateway", "agent_container"}:
        raise ValueError(f"unsupported agent resource component {agent_component!r}")
    openclaw_pod, openclaw_node = _gateway_target(
        cluster, pod_selector or f"app={agent}"
    )
    cgroup_dir = trace_dir / "data/shell/prometheus/cgroup"
    gateway_sampler = _start_cgroup_sampler(
        cluster,
        cluster.namespace,
        openclaw_pod,
        gateway_container,
        cgroup_dir / f"{agent_component}.csv",
    )
    watcher = SandboxWatcher(
        cluster,
        openshell_ns,
        workspace,
        cgroup_dir,
        expected_node=expected_node,
        allow_cross_node=allow_cross_node,
        pod_listing=pod_listing,
    )
    watcher.start()
    try:
        pod, completed_before_collection = _wait_for_results(cluster, job)
        shell = _copy_results(cluster, trace_dir, pod)
        agent_profile_path: Path | None = None
        telemetry_error: AgentTelemetryError | None = None
        if agent_telemetry_file is not None:
            if agent_harness is None:
                telemetry_error = AgentTelemetryError(
                    "agent_harness is required when agent_telemetry_file is configured"
                )
            else:
                try:
                    agent_profile_path = collect_agent_telemetry(
                        cluster,
                        pod=openclaw_pod,
                        container=gateway_container,
                        remote_file=agent_telemetry_file,
                        harness=agent_harness,
                        shell_dir=shell,
                    )
                except AgentTelemetryError as exc:
                    # Release the result pod even when the agent did not emit
                    # its declared telemetry contract.
                    telemetry_error = exc
        if not completed_before_collection:
            _acknowledge_collection(cluster, pod)
            _wait_for_job(cluster, job)
    finally:
        try:
            _stop_cgroup_samplers([gateway_sampler])
        finally:
            watcher.stop(expected_cgroup_quota)

    end = time.time()
    if telemetry_error is not None:
        raise RuntimeError(str(telemetry_error)) from telemetry_error
    (shell / "terminal.log").write_text(
        cluster.run(["-n", cluster.namespace, "logs", pod, "-c", "driver"], check=False)
    )

    summary = _read_summary(shell)
    conversational = conversational_trace(trace_dir)
    facts = collect_facts(
        trace_dir=trace_dir,
        summary=summary,
        records=watcher.snapshot(),
        agent=agent,
        workspace=workspace,
        prewarm_requested=prewarm_requested,
        warm_pool_slot=warm_pool_slot,
        warm_pool_size=warm_pool_size,
        target_node=expected_node
        or (cluster.node if not allow_cross_node else "cross-node-allowed"),
        openclaw_node=openclaw_node,
        conversational=conversational,
        recovered=completed_before_collection,
        start=start,
    )
    scenario = classify(facts)
    lifecycle = render(facts, scenario)
    _write_lifecycle(shell, lifecycle)
    if watcher.errors:
        raise RuntimeError(f"sandbox cgroup watcher failed: {watcher.errors[0]}")
    if lifecycle["status"] != "ready":
        raise RuntimeError(
            f"sandbox lifecycle did not reach Ready for {session_id}: {lifecycle}"
        )

    mock_edges = _read_mock_edges(cluster, mock_deployment, session_id, jaeger_io_lock)
    traces = shell / "traces"
    native_profile_available = agent_profile_path is not None
    jaeger_error: RuntimeError | None = None
    try:
        _export_traces(
            traces=traces,
            start=start,
            end=end,
            jaeger=jaeger,
            jaeger_supplier=jaeger_supplier,
            jaeger_io_lock=jaeger_io_lock,
            session_id=session_id,
            otel_service=otel_service,
        )
    except RuntimeError as exc:
        if not native_profile_available or "jaeger returned no shell traces" not in str(exc).lower():
            raise
        jaeger_error = exc
        traces.mkdir(parents=True, exist_ok=True)
        (traces / "raw_traces.json").write_text("[]\n", encoding="utf-8")
    raw = load_traces(traces / "raw_traces.json")
    has_current_jaeger_trace = any(has_session(trace, session_id) for trace in raw)
    if not has_current_jaeger_trace and not native_profile_available:
        raise RuntimeError(
            f"Jaeger returned traces but none matched session {session_id}"
        )
    driver_start_us = int(start * 1_000_000)
    driver_end_us = int(end * 1_000_000)
    try:
        driver_start_us = int(float(summary.get("start_unix", start)) * 1_000_000)
        driver_end_us = int(float(summary.get("end_unix", end)) * 1_000_000)
    except (TypeError, ValueError):
        pass
    filtered = rewrite_filtered_jaeger(
        trace_dir,
        raw if has_current_jaeger_trace else [],
        session_id,
        driver_start_us,
        driver_end_us,
    )
    if not filtered and not native_profile_available:
        raise RuntimeError(
            f"No Jaeger traces matched session/time window for {session_id}"
        )
    current_trace_ids = {str(trace.get("traceID") or "") for trace in filtered}
    driver_run_key = (
        load_driver_replay_run_key(shell / "requests.jsonl")
        if agent_harness is not None
        else ""
    )
    run_key = swe_staged_run_key or driver_run_key or hashlib.sha256(
        str(trace_dir.parents[1].resolve()).encode("utf-8")
    ).hexdigest()[:32]
    edge_run_key = driver_run_key or run_key
    session_edges = _session_edges(
        mock_edges, session_id, current_trace_ids, edge_run_key
    )
    if not session_edges:
        raise RuntimeError(
            f"No current mock edges matched the Jaeger trace IDs or replay key for {session_id}"
        )
    (shell / "mock_edges.jsonl").write_text(
        "\n".join(session_edges) + "\n", encoding="utf-8"
    )
    if annotate_first_action(
        lifecycle,
        scenario,
        first_openshell_action_ms(filtered),
        session_id,
    ):
        _write_lifecycle(shell, lifecycle)

    try:
        collect_prometheus(
            shell / "prometheus",
            start=start,
            end=end,
            ns_openclaw=cluster.namespace,
            ns_openshell=openshell_ns,
            openclaw_pod=openclaw_pod,
        )
    except Exception as exc:
        # Prometheus is optional telemetry. Never turn a collector outage into
        # a failed trace; keep the manifest so downstream analysis can report
        # the gap explicitly.
        reason = f"Prometheus collection failed; continuing without metrics: {exc}"
        log_phase(f"telemetry: {reason}")
        write_prometheus_report(
            shell / "prometheus",
            skipped_prometheus_report(
                start=start,
                end=end,
                reason=reason,
                ns_openclaw=cluster.namespace,
                ns_openshell=openshell_ns,
                openclaw_pod=openclaw_pod,
            ),
        )
    profile_v2(
        traces=traces / "raw_traces.json",
        mock_edges=shell / "mock_edges.jsonl",
        prom=shell / "prometheus",
        out=shell / "profile-v2",
        driver_requests=shell / "requests.jsonl",
        sandbox_lifecycle=shell / "sandbox_lifecycle.json",
    )
    (shell / "profile-v2" / "measurement_source.json").write_text(
        json.dumps(
            {
                "schema": "agentic.trace-replay.measurement-source.v1",
                "agent": agent_harness or "openclaw",
                "agent_native_profile": native_profile_available,
                "jaeger_spans": bool(filtered),
                "jaeger_no_spans_reason": str(jaeger_error) if jaeger_error else None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    analyze_per_turn(traces, shell / "prometheus", trace_dir / "analysis")
    backend_dir = trace_dir / (
        "data/appworld" if backend.benchmark == "appworld" else "data/backend"
    )
    backend_dir.mkdir(parents=True, exist_ok=True)
    session_events = _collect_backend_events(
        cluster,
        backend,
        session_id,
        start,
        current_trace_ids,
        run_key=run_key,
        end=end,
        report_path=backend_dir / "collection_report.json",
    ).events
    (backend_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(event, separators=(",", ":")) for event in session_events)
        + ("\n" if session_events else ""),
        encoding="utf-8",
    )
    write_backend_calls(session_events, backend_dir / "backend_calls.csv")
    validate_collected_trace(trace_dir, session_id, backend, session_events)
    metadata = {
        "job": job,
        "agent": agent,
        "session_id": session_id,
        "start": start,
        "end": end,
        "target_node": cluster.node if not allow_cross_node else "cross-node-allowed",
        "openclaw_node": openclaw_node,
        "sandbox_nodes": sorted(
            {str(record.get("node")) for record in facts.pods if record.get("node")}
        ),
    }
    (trace_dir / "trace.json").write_text(json.dumps(metadata, indent=2))
