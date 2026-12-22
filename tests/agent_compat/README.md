# Offline CLI compatibility matrix

From the repository root, use a Linux environment with Bubblewrap, the
Unsloth CLI dependencies, and trusted local binaries. No model or account
is needed. The network namespace has loopback only. An empty temporary
filesystem keeps the client's home and project away from checkout instructions.

```bash
bwrap --unshare-net --ro-bind / / --dev /dev --tmpfs /tmp --setenv TMPDIR /tmp \
  python tests/agent_compat/run.py \
  --client "codex:stable=$(command -v codex)" \
  --client "claude:stable=$(command -v claude)" \
  --window 32768 --window 65536
```

Repeat `--client` with `codex` or `claude` and a channel label of `minimum`,
`stable`, `latest` or `preview`, for example `--client codex:preview=/opt/preview/bin/codex`.
Supply each executable explicitly. Labels identify your installations. The
runner prints their actual versions and never installs or updates them.
Each client runs at every supplied window, defaulting to 32768. A failure
in any case exits nonzero.

The runner substitutes Studio discovery and model status, then uses the
checkout's lean launcher and scripted loopback SSE responses. Both clients
must return two known answers and send prior history. Claude runs with
`--print` and then `--continue`. Codex uses app-server stdio, checks the model
catalog and empty MCP inventory, verifies streamed text, reasoning usage
and the effective context window, and interrupts a third in-flight turn.
The fixture accepts any prompt size. It measures neither real inference
quality nor how many tokens fit. The namespace isolates networking only.
