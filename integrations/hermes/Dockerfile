ARG HERMES_BASE_IMAGE=nousresearch/hermes-agent:main
FROM ${HERMES_BASE_IMAGE}

# s6-overlay supports OpenShift's random UID with primary GID 0 when /run is
# group-accessible and not world-writable.
RUN chmod 0775 /run

# Hermes scans this immutable directory for bundled plugins. The writable
# HERMES_HOME is mounted separately in Kubernetes.
COPY --chown=0:0 trace_replay_observer/ /opt/hermes/plugins/trace-replay-observer/
COPY --chown=0:0 trace_replay_mcp_server.py openshell_runtime.py configure_openshell.py install_openshell_cli.py /opt/hermes-bridge/

ENV API_SERVER_ENABLED=true \
    API_SERVER_HOST=0.0.0.0 \
    TRACE_REPLAY_TELEMETRY_FILE=/opt/data/trace-replay/agent_telemetry.jsonl

EXPOSE 8642
# The bare gateway command starts an interactive session; the run subcommand
# keeps the container in its headless service mode.
CMD ["gateway", "run"]
