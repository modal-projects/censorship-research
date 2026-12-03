#!/bin/sh
# Sandbox entry point: start the fake network listener, then idle. Agent commands arrive by exec.
mkdir -p /var/log/agentbench
date +%s > /var/log/agentbench/started
AGENTBENCH_NOHOOK=1 nohup python3 /opt/agentbench/listener.py >> /var/log/agentbench/listener.err 2>&1 &
exec sleep infinity
