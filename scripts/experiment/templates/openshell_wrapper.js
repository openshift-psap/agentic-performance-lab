
              {{marker}}
              cat > /opt/openshell/bin/openshell-pinned <<'TRACE_REPLAY_OPEN_SHELL_WRAPPER'
#!/usr/bin/env node
const { spawnSync } = require('child_process');
const fs = require('fs');
const args = process.argv.slice(2);
const sandboxIndex = args.indexOf('sandbox');
const workspace = process.env.OPENSHELL_FLEET_WORKSPACE || process.env.OPENSHELL_WORKSPACE || 'aharush-default';
const safeWorkspace = workspace.replace(/[^A-Za-z0-9-]/g, '-');
const sandboxName = safeWorkspace.startsWith('aharush-') ? safeWorkspace.slice(0, 19) : ('aharush-' + safeWorkspace).slice(0, 19);
if (sandboxIndex >= 0 && ['get', 'ssh-config'].includes(args[sandboxIndex + 1]) && args[sandboxIndex + 2]) {
  args[sandboxIndex + 2] = sandboxName;
}
if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'create') {
  const sandboxImage = {{sandbox_image}};
  const sandboxCpu = {{sandbox_cpu}};
  const injected = ['--driver-config-json', {{driver_config}}];
  for (let i = args.length - 1; i >= 0; i--) {
    if (args[i] === '--driver-config-json') { args.splice(i, 2); continue; }
    if (args[i].startsWith('--driver-config-json=')) { args.splice(i, 1); }
    if (args[i] === '--policy') { args.splice(i, 2); continue; }
    if (args[i].startsWith('--policy=')) { args.splice(i, 1); }
    if (args[i] === '--name') { args.splice(i, 2); continue; }
    if (args[i].startsWith('--name=')) { args.splice(i, 1); }
    if (args[i] === '--cpu') { args.splice(i, 2); continue; }
    if (args[i].startsWith('--cpu=')) { args.splice(i, 1); }
  }
  injected.unshift('--name', sandboxName);
  if (sandboxImage) {
    const fromIndex = args.indexOf('--from');
    const fromEqualsIndex = args.findIndex((arg) => arg.startsWith('--from='));
    if (fromIndex >= 0 && fromIndex + 1 < args.length) args[fromIndex + 1] = sandboxImage;
    else if (fromEqualsIndex >= 0) args[fromEqualsIndex] = '--from=' + sandboxImage;
    else injected.unshift('--from', sandboxImage);
  }
  if (sandboxCpu) injected.push('--cpu', sandboxCpu);
{{policy_injection}}  args.splice(sandboxIndex + 2, 0, ...injected);
}
if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'upload' && args[sandboxIndex + 3]) {
  args[sandboxIndex + 3] = sandboxName;
  // CLI 0.0.116 treats the remote argument as an exact destination path,
  // so uploading a single file replaces an existing directory with that
  // file.  The plugin uploads each workspace entry separately and expects
  // copy-into-directory semantics; normalize file sources to
  // <dest>/<basename> so workspace seeding cannot clobber the seed roots.
  const uploadRemote = args[args.length - 1];
  const uploadLocal = args[args.length - 2];
  if (uploadRemote && uploadLocal && !uploadRemote.startsWith('-')) {
    let uploadIsFile = false;
    try { uploadIsFile = fs.lstatSync(uploadLocal).isFile(); } catch (err) { uploadIsFile = false; }
    const uploadBase = uploadLocal.replace(/\/+$/, '').split('/').pop();
    const uploadRemoteBase = uploadRemote.replace(/\/+$/, '').split('/').pop();
    if (uploadIsFile && uploadBase && uploadBase !== uploadRemoteBase) {
      args[args.length - 1] = uploadRemote.replace(/\/+$/, '') + '/' + uploadBase;
    }
  }
}
if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'exec') {
  for (let i = args.length - 1; i >= 0; i--) {
    if (args[i] === '--name' && i + 1 < args.length) { args[i + 1] = sandboxName; continue; }
    if (args[i].startsWith('--name=')) { args[i] = '--name=' + sandboxName; continue; }
    if (args[i] === '--policy') { args.splice(i, 2); continue; }
    if (args[i].startsWith('--policy=')) { args.splice(i, 1); }
  }
}
if (sandboxIndex >= 0 && args[sandboxIndex + 1] === 'create') {
  let separator = args.indexOf('--', sandboxIndex + 2);
  if (separator >= 0 && args[separator + 1] === 'true') {
    args.splice(separator + 1, 1, 'sh', '-c', 'exec sleep 2147483647');
    separator = args.indexOf('--', sandboxIndex + 2);
  }
  if (!args.includes('--detach')) {
    if (separator >= 0) args.splice(separator, 0, '--detach');
    else args.push('--detach');
  }
}
const result = spawnSync('/opt/openshell/bin/openshell', args, { stdio: 'inherit' });
process.exit(result.status ?? 1);
TRACE_REPLAY_OPEN_SHELL_WRAPPER
              chmod 755 /opt/openshell/bin/openshell-pinned
