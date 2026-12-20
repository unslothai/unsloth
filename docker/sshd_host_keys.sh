#!/bin/sh
# Installed as /usr/sbin/sshd (the real binary is diverted to /usr/sbin/sshd.real).
# The image ships without host keys so every container mints its own, and
# studio_launch.sh does that when PUBLIC_KEY / SSH_KEY is set. Hosts that replace
# the entrypoint and start sshd themselves (Vast.ai, RunPod and similar) never run
# the launcher, so a bare sshd found no host key and exited, and the instance
# accepted no ssh connection. ssh-keygen -A only fills in missing keys, so a
# container keeps the keys it minted first.
set -e
ssh-keygen -A >/dev/null
mkdir -p /run/sshd
exec /usr/sbin/sshd.real "$@"
