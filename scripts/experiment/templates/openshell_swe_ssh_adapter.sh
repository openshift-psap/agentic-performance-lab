mv /opt/openshell/bin/ssh /opt/openshell/bin/ssh-real
cat > /opt/openshell/bin/ssh <<'TRACE_REPLAY_SWE_SSH_ADAPTER'
{{adapter}}
TRACE_REPLAY_SWE_SSH_ADAPTER
chmod 755 /opt/openshell/bin/ssh
