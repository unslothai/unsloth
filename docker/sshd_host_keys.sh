#!/bin/sh
# Installed as /usr/sbin/sshd (real binary diverted to sshd.real): hosts that skip the
# launcher (Vast.ai, RunPod) start sshd directly on an image shipped without host keys.
set -e
ssh-keygen -A >/dev/null
mkdir -p /run/sshd
exec /usr/sbin/sshd.real "$@"
