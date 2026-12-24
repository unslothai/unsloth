# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A managed account's tools cannot reach the owner's Blender MCP bridge, which runs any Python it is sent."""

import socket
import subprocess
import sys

import pytest

from core.inference import tool_confinement

_BLENDER_BRIDGE_PORT = 9876

_CONNECT = (
    "import socket, sys\n"
    "for port in sys.argv[1:]:\n"
    "    s = socket.socket()\n"
    "    try:\n"
    "        s.connect(('127.0.0.1', int(port))); print(port, 'CONNECTED')\n"
    "    except OSError as e:\n"
    "        print(port, 'refused', e.errno)\n"
)


def test_the_macos_profile_denies_the_bridge_port_after_the_ip_grant(monkeypatch):
    profile = tool_confinement.macos_profile(read_roots = [], hidden_roots = [], writable_roots = [])
    allow = profile.index('(allow network-outbound (remote ip "*:*"))')
    deny = profile.index(f'(deny network-outbound (remote ip "localhost:{_BLENDER_BRIDGE_PORT}"))')
    assert deny > allow


@pytest.mark.skipif(
    sys.platform != "linux" or tool_confinement.landlock_abi() < 6,
    reason = "needs a kernel able to apply the managed Landlock ruleset",
)
def test_a_confined_child_cannot_connect_to_the_blender_bridge(monkeypatch):
    tc = tool_confinement
    read_only = tc._FS_EXECUTE | tc._FS_READ_FILE | tc._FS_READ_DIR
    monkeypatch.setattr(tc, "_landlock_rules", lambda abi, site: [("/", read_only)])
    bridge, other = socket.socket(), socket.socket()
    try:
        try:
            bridge.bind(("127.0.0.1", _BLENDER_BRIDGE_PORT))
        except OSError:
            pytest.skip("port 9876 is in use on this host")
        other.bind(("127.0.0.1", 0))
        bridge.listen(1)
        other.listen(1)
        confinement = tc._linux_confinement("/tmp/site")
        assert confinement is not None
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                _CONNECT,
                str(_BLENDER_BRIDGE_PORT),
                str(other.getsockname()[1]),
            ],
            preexec_fn = confinement.preexec,
            capture_output = True,
            text = True,
            timeout = 60,
        ).stdout.split("\n")
        assert out[0].startswith(f"{_BLENDER_BRIDGE_PORT} refused"), out
        # Every other port, loopback included, stays reachable.
        assert out[1].endswith("CONNECTED"), out
    finally:
        bridge.close()
        other.close()
