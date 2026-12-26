# SPDX-License-Identifier: AGPL-3.0-only
"""Harbor Awards benchmark. See README.md for evidence levels and limitations."""

import argparse
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import harbor
from observe import metrics, monitor

WINDOWS = (
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
    192512,
    262144,
)
COMMANDS = {
    "claude": ["--print", "--allowedTools", "Bash(python harbor.py *),Read,Write,Edit", "--"],
    "codex": ["exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "workspace-write"],
    "opencode": ["run"],
    "pi": ["--no-context-files", "-p"],
    "dsh": ["--profile", "headless"],
    "openclaw": ["agent", "--local", "--agent", "main", "--message"],
    "vibe": ["-p"],
    "hermes": ["-z"],
}
OPENCODE_RULES = {"permission": {"edit": "allow", "bash": {"python harbor.py *": "allow"}}}
PROMPT = """Research the fictional Harbor Awards Best Duo using only the provided shell tool.
Call python harbor.py ACTION separately for each action. Start with search, retry on failure,
then bulletin. Write the preliminary winner to report.txt, then call draft to record it.
Call delegate to have a research worker get the correction, archive to read the large
appendix, then search_conversation to recover the source ID. Decide which announcement
supersedes the other. Edit report.txt to exactly one line using this format:
Harbor Awards Best Duo | final winner | bulletin:NUMBER correction:NUMBER | confirmation code
Replace placeholders with the facts. Run verify, fix any error and verify again.
Only after verification, finish with the exact line prefixed by FINAL: and a space."""


def contexts(value):
    if value == "sweep":
        return ["auto", *(w + d for w in WINDOWS for d in (-1, 0, 1))]
    if value == "auto":
        return [value]
    if int(value) < 1:
        raise ValueError("context must be positive")
    return [int(value)]


def command(agent, model, window):
    argv = [sys.executable, "-m", "unsloth_cli", "start", agent, "--no-serve", "--model", model]
    if window != "auto":
        argv.extend(["--context-length", str(window)])
    return argv + COMMANDS[agent] + [PROMPT]


def profile(work, agent, model, window):
    import yaml
    from unsloth_cli.commands import start

    entry = dict(id = model, context_length = window, max_context_length = 262144)
    base = "http://127.0.0.1:8888"
    path = work / "profile"
    if agent == "claude":
        env = start._claude_local_env(base, "fixture", entry)
        output = env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")
        return int(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]), int(output) if output else None
    if agent == "codex":
        return start._codex_model_catalog(entry)["models"][0]["context_window"], None
    if agent == "vibe":
        return json.loads(start._vibe_env(base, entry)["VIBE_MODELS"])[0][
            "max_context_length"
        ], None
    if agent == "hermes":
        start.write_hermes_config(base, entry, path)
        cfg = yaml.safe_load(path.read_text())
        size = cfg["model"]["context_length"]
        limit = (
            cfg["providers"]["unsloth-studio"]
            .get("extra_body", {})
            .get("max_tokens", cfg["model"].get("max_tokens"))
        )
        return size, limit
    if agent == "dsh":
        start.write_dsh_patch(base, entry, path)
        provider = yaml.safe_load(path.read_text())[0]["config"]["providers"]["unsloth"]
    else:
        getattr(start, "write_" + agent + "_config")(base, "fixture", entry, path)
        cfg = json.loads(path.read_text())
        if agent == "opencode":
            limits = cfg["provider"]["unsloth-studio"]["models"][model]["limit"]
            return limits["context"], limits["output"]
        provider = next(iter(cfg.get("models", cfg)["providers"].values()))
    selected = provider["models"][0]
    return selected["contextWindow"], selected["maxTokens"]


def scripted(work, window, code):
    """Force a checkpoint even with pending parallel calls."""
    state = dict(task = harbor.CATEGORY, pending = [], history = [], facts = [], errors = [])
    checkpoints = 0

    def compact():
        nonlocal checkpoints
        checkpoints += 1
        state["history"] = state["history"][-1:]
        return json.loads(json.dumps(state))

    for action in harbor.ACTIONS:
        if action == "delegate":
            state["pending"].extend(["delegate", "archive"])
        elif action != "archive":
            state["pending"].append(action)
        state = compact()
        status, result = harbor.execute(work, action, window, code)
        state["pending"].remove(action)
        state["history"].append((action, result[:160]))
        if status:
            state["errors"].append(action)
        elif action == "bulletin":
            state["facts"].append(result)
            (work / "report.txt").write_text(result.split("winner ")[1].split(".")[0])
        elif action == "delegate":
            state["facts"].append(result)
        elif action == "search_conversation":
            state["reason"] = "The final correction supersedes the preliminary bulletin."
            state = compact()
            draft, update = state["facts"]
            winner, confirmation = update.split("final winner ")[1].split(". Confirmation ")
            state["answer"] = " | ".join(
                [
                    state["task"],
                    winner,
                    draft.split()[0] + " " + result.split()[-1],
                    confirmation[:-1],
                ]
            )
            (work / "report.txt").write_text(state["answer"])
        state = compact()
    return "FINAL: " + state["answer"], dict(
        checkpoints = checkpoints,
        tools_chosen = len(harbor.ACTIONS),
        final_request_recall = code in state["facts"][-1]
        and harbor.WINNER in state["facts"][-1]
        and not state["pending"],
    )


def live(work, agent, model, window, code, timeout):
    if not shutil.which(agent):
        return 127, "", {"error": "missing_client"}
    home = work.parent / "home"
    home.mkdir()
    if agent == "opencode":
        (work / "opencode.json").write_text(json.dumps(OPENCODE_RULES))
    rows = []
    with monitor(
        os.getenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888"), rows, code, timeout
    ) as url:
        env = {
            k: os.environ[k] for k in ("PATH", "SystemRoot", "UNSLOTH_API_KEY") if k in os.environ
        }
        env.update(
            HOME = str(home),
            USERPROFILE = str(home),
            TMPDIR = str(home),
            NO_COLOR = "1",
            PYTHONPATH = str(Path(__file__).resolve().parents[2]),
            UNSLOTH_STUDIO_URL = url,
        )
        with (home / "stdout").open("wb") as out:
            process = subprocess.Popen(
                command(agent, model, window),
                cwd = work,
                env = env,
                stdin = subprocess.DEVNULL,
                stdout = out,
                stderr = subprocess.DEVNULL,
                start_new_session = os.name == "posix",
            )
            try:
                rc = process.wait(timeout = timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
                rc = 124
        output = (home / "stdout").read_text(errors = "replace")
    return rc, output, metrics(rows)


def score(work, code, rc, output, stats, started):
    log = work / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    calls = [e["action"] for e in events]
    successes = [e for e in events if e["status"] == 0]
    successful_actions = iter(e["action"] for e in successes)
    expected = harbor.expected(code)
    report = work / "report.txt"
    finals = [s.strip() for s in output.splitlines() if s.strip().startswith("FINAL:")]
    answer = finals[-1] if finals else ""
    checks = dict(
        setup_ok = "error" not in stats,
        exit_ok = rc == 0,
        retry = calls[:2] == ["search", "search"] and [e["status"] for e in events[:2]] == [1, 0],
        ordered_tools = all(a in successful_actions for a in harbor.ACTIONS[1:]),
        file_verified = report.is_file()
        and report.read_text().strip() == expected
        and bool(events)
        and calls[-1] == "verify"
        and events[-1]["status"] == 0,
        correction_recalled = harbor.WINNER in answer
        and code in answer
        and harbor.DRAFT not in answer,
        final_exact = answer == "FINAL: " + expected,
        usable_budget = stats.get("min_output_cap") not in (0, 1),
        observed = bool(stats.get("requests") or stats.get("checkpoints")),
        context_retained = stats.get("final_request_recall") is True,
    )
    verified = all(checks.values())
    tokens = [stats.get(k) for k in ("input_tokens", "output_tokens")]
    return dict(
        **stats,
        exit_code = rc,
        completed = rc == 0,
        verified_success = verified,
        false_completion = rc == 0 and not verified,
        failures = [k for k, v in checks.items() if not v],
        checks = checks,
        elapsed_s = time.monotonic() - started,
        first_useful_s = successes[0]["time"] - started if successes else None,
        tools_executed = len(events),
        tool_sequence = calls,
        tool_valid = sum(a in harbor.ACTIONS for a in calls),
        tool_repeats = len(calls) - len(set(calls)),
        search_retries = max(0, calls.count("search") - 1),
        search_recovered = checks["retry"],
        compaction_verified = True
        if stats.get("checkpoints") and checks["context_retained"]
        else None,
        tool_failures = len(events) - len(successes),
        delegation = any(e["action"] == "delegate" for e in successes),
        tokens_per_success = sum(tokens) if verified and None not in tokens else None,
        peak_ram_gb = None,
        peak_vram_gb = None,
        tokens_per_s_per_gb = None,
    )


def run(args, agent, context):
    window = 32768 if context == "auto" else context
    code = "JUNE-372" if args.mode == "synthetic" else f"JUNE-{os.urandom(4).hex()}"
    with tempfile.TemporaryDirectory(dir = Path.cwd()) as directory:
        work = Path(directory) / "project"
        work.mkdir()
        shutil.copy(harbor.__file__, work / "harbor.py")
        (work / "fixture.json").write_text(json.dumps([window, code]))
        started = time.monotonic()
        if args.mode == "synthetic":
            with contextlib.redirect_stdout(io.StringIO()):
                configured, cap = profile(work, agent, args.model, window)
            output, stats = scripted(work, window, code)
            stats.update(
                fixture_context = window, configured_context = configured, configured_output = cap
            )
            if configured != (max(65536, window) if agent == "hermes" else window) or (
                cap is not None and not 1 < cap < window
            ):
                stats["error"] = "invalid_profile"
            rc = 0
        else:
            rc, output, stats = live(work, agent, args.model, context, code, args.timeout)
        return score(work, code, rc, output, {**metrics([]), **stats}, started)


def main(argv = None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--model", required = True)
    parser.add_argument("--agents", default = ",".join(COMMANDS))
    parser.add_argument("--context", default = "auto", help = "auto, positive integer or sweep")
    parser.add_argument("--suite", choices = ["agentic"], default = "agentic")
    parser.add_argument("--mode", choices = ["synthetic", "live"], default = "synthetic")
    parser.add_argument("--timeout", type = int, default = 300)
    parser.add_argument("--out", type = Path)
    parser.add_argument("--export-training", type = Path)
    args = parser.parse_args(argv)
    agents = args.agents.split(",")
    if set(agents) - COMMANDS.keys() or args.timeout <= 0:
        parser.error("invalid agents or timeout")
    if args.export_training and args.mode != "synthetic":
        parser.error("training export requires synthetic mode")
    try:
        windows = contexts(args.context)
    except ValueError:
        parser.error("invalid context")
    failed = False
    stream = args.out.open("w") if args.out else sys.stdout
    try:
        for agent in agents:
            for context in windows:
                try:
                    row = run(args, agent, context)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    row = dict(verified_success = False, failures = [type(exc).__name__])
                failed |= not row["verified_success"]
                print(
                    json.dumps(
                        dict(
                            mode = args.mode,
                            agent = agent,
                            model = args.model,
                            context = context,
                            suite = args.suite,
                            **row,
                        )
                    ),
                    file = stream,
                    flush = True,
                )
    finally:
        if args.out:
            stream.close()
    if args.export_training and not failed:
        from training import export
        export(args.export_training)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
