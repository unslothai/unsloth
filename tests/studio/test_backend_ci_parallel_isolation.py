# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Files ignored by the parallel run must also run in a serial step, and the guard checks both."""

import ast
import fnmatch
import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from ci_run_elsewhere import ALSO_HERE, named_paths  # noqa: E402

WORKFLOWS = [
    REPO_ROOT / ".github" / "workflows" / name
    for name in (
        "studio-backend-ci.yml",
        "distributed-cpu-ci.yml",
        "core-repo-tests-ci.yml",
        "studio-cross-tests-ci.yml",
        "studio-contract-tests-ci.yml",
        "studio-installer-tests-ci.yml",
    )
]
REPO_JOBS = (
    "core-repo-tests",
    "distributed-cpu-tests",
    "studio-cross-tests",
    "studio-contract-tests",
    "studio-installer-tests",
)

# (ignored path, why it cannot share a worker)
ISOLATED = [
    ("tests/studio/load_freeze", "wall-clock latency bounds"),
    ("tests/studio/test_hardware_dispatch_matrix.py", "mutates hardware.py globals"),
    ("tests/studio/test_is_mlx_dispatch_gate.py", "mutates hardware.py globals"),
    ("tests/studio/test_xpu_spoof_pipeline.py", "mutates hardware.py globals"),
    ("tests/studio/test_mlx_context_platform_matrix.py", "mutates hardware.py globals"),
]


def _jobs() -> dict:
    jobs = {}
    for path in WORKFLOWS:
        more = yaml.safe_load(path.read_text(encoding = "utf-8"))["jobs"]
        assert not set(jobs) & set(more), f"job ids shared by workflows: {set(jobs) & set(more)}"
        jobs.update(more)
    return jobs


def _entries(job_name: str) -> list[dict]:
    """Skips entries with no selection key; the floor spot-check leg names its files directly."""
    job = _jobs()[job_name]
    include = job.get("strategy", {}).get("matrix", {}).get("include", [])
    return [entry for entry in include if "selection" in entry]


def _selections(job_name: str) -> list[str]:
    return [" ".join(entry["selection"].split()) for entry in _entries(job_name)]


_WORKERS = re.compile(r"\$\{\{ matrix\.workers \|\| (\d+) \}\}")


def _expand(line: str, entry: dict) -> str:
    """One shard's command: its selection, and its `workers` or the expression's default."""
    line = line.replace("${{ matrix.selection }}", " ".join(entry["selection"].split()))
    return _WORKERS.sub(lambda match: str(entry.get("workers", match.group(1))), line)


def _commands_in(job_name: str, backend: bool | None = None) -> list[str]:
    """Expands `${{ matrix.selection }}` from this job's matrix; `backend` keeps studio/backend (True) or root (False) steps."""
    job = _jobs()[job_name]
    commands = []
    elsewhere = " ".join(f"--ignore={path}" for path in sorted(set(named_paths()) - ALSO_HERE))
    for step in job.get("steps", []):
        in_backend = step.get("working-directory") == "studio/backend"
        if backend is not None and in_backend is not backend:
            continue
        joined = re.sub(r"\\\s*\n\s*", " ", str(step.get("run", "")))
        for line in joined.splitlines():
            line = line.strip()
            if "python -m pytest" not in line or line.startswith("#"):
                continue
            if "${{ matrix.selection }}" in line:
                commands.extend(_expand(line, entry) for entry in _entries(job_name))
            else:
                commands.append(line.replace("$elsewhere", elsewhere))
    return commands


# Jobs that run some of another job's test files with that job's steps, picked by .github/scripts/distributed_ci_plan.py.
PLANNED = {
    "affected-cpu-tests": "distributed-cpu-tests",
    "affected-cp-floor-pins": "cp-floor-pins",
    "affected-core-repo-tests": "core-repo-tests",
    "record-core-repo-tests": "core-repo-tests",
}


def _pytest_commands() -> list[str]:
    return [
        command
        for job_name in _jobs()
        if job_name not in PLANNED
        for command in _commands_in(job_name)
    ]


def test_a_planned_job_has_the_steps_checked_here():
    for planned, full in PLANNED.items():
        assert _jobs()[planned]["steps"] == _jobs()[full]["steps"], planned


def _collects(command: str, path: str) -> bool:
    """Reads `--ignore-glob` as well as `--ignore`; backend shards differ only by the glob they exclude."""
    tokens = command.split()
    roots, ignores, globs = [], [], []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--ignore-glob="):
            globs.append(token.split("=", 1)[1].strip("'\""))
        elif token.startswith("--ignore="):
            ignores.append(token.split("=", 1)[1].rstrip("/"))
        elif token == "--deselect":
            index += 1
        elif token.startswith("tests/") or token == "tests":
            roots.append(token.rstrip("/"))
        index += 1

    def under(prefix, candidate):
        return candidate == prefix or candidate.startswith(prefix + "/")

    def rooted(root, candidate):
        # A glob root (tests/test_fsdp2_*.py) is expanded by bash before pytest sees it.
        if any(char in root for char in "*?["):
            return fnmatch.fnmatch(candidate, root)
        return under(root, candidate)

    if any(under(ignore, path) for ignore in ignores):
        return False
    if any(_ignore_glob_hits(pattern, path) for pattern in globs):
        return False
    return any(rooted(root, path) for root in roots)


def _ignore_glob_hits(pattern: str, path: str) -> bool:
    """Matches as pytest's `--ignore-glob` does: the pattern, or `*/` plus the pattern, matches the path."""
    return fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, f"*/{pattern}")


# Repo-root and backend jobs split by matrix selection; the shape test keeps the sets disjoint.


def _over_the_repo_tests(command: str) -> bool:
    return any(command in _commands_in(job_name, backend = False) for job_name in REPO_JOBS)


# Ignored in the parallel run and rerun serially; dropping the rerun would be silent.
BACKEND_ISOLATED = [
    ("tests/test_streaming_stripper.py", "times itself against a reference in the same process"),
    ("tests/test_llama_cpp_wait_for_vram_settle.py", "asserts elapsed < 0.05"),
    ("tests/test_tool_xml_strip.py", "asserts a regex benchmark under 0.1s"),
    ("tests/test_diffusion_checkpoint_resume.py", "compares one duration against another"),
    (
        "tests/test_tool_output_streaming.py",
        "compares when a callback fired against when the child exited",
    ),
    ("tests/test_web_fetch_extraction.py", "compares parse time at two input sizes"),
    ("tests/test_tool_call_parser_strict.py", "compares parse time at two nesting depths"),
    ("tests/test_pr5624_regressions.py", "R1 parser's 1s bound exceeded under CPU contention"),
    (
        "tests/test_web_tools_overlap.py",
        "compares an overlapped batch's duration against a serial one",
    ),
    # Found by staging; the scan cannot find it (see below).
    (
        "tests/test_tunnel_safe_long_post.py",
        ":101 requires len(chunks) > 2, which one 100ms stall falsifies",
    ),
    ("tests/test_scan_loras_off_event_loop.py", "counts heartbeats during a 0.3s sleep"),
    (
        "tests/test_diffusion_int8_cutlass_quick_race.py",
        "asserts a render starts within 0.08s while the deferred CUTLASS race runs (#21598)",
    ),
    (
        "tests/test_diffusion_int8_cutlass_batch_huge_idle.py",
        "asserts renders start within 0.1s while the 16384-row CUTLASS race runs in idle spells or is paced",
    ),
    (
        "tests/test_diffusion_int8_cutlass_priced_race.py",
        "asserts renders wait under 0.05-0.1s while priced CUTLASS race points wait for credit",
    ),
    ("tests/test_anthropic_messages.py", "counts SSE keepalives emitted during a 0.24s stall"),
    # Tight at :400: `assert elapsed < 0.2` around a 0.03s join.
    ("tests/test_profile_stats.py", ":400 asserts elapsed < 0.2 around a 0.03s join"),
    # Timing-tight at :1101 (patched 0.3s budget vs 1.98s cold path); mutates keepwarm globals.
    (
        "tests/test_media_auto_switch.py",
        ":1101 asserts started.is_set() under a patched 0.3s budget on a 1.98s cold path, "
        "and writes keepwarm globals at :2628-2630",
    ),
]

# Only clock-derived comparisons are scanned; timer races that assert results are not flagged.

# Below this an elapsed bound is within one scheduler quantum under -n 4 on four vCPUs.
TIGHT_BOUND_S = 0.1


def _over_the_backend(command: str) -> bool:
    return any(selection in command for selection in _selections("pytest"))


def _backend_parallel() -> list[str]:
    """Every -n backend run, matrix shards and named-file steps alike; they share the same four vCPUs."""
    return [
        command
        for job_name in ("pytest", "studio-cross-tests")
        for command in _commands_in(job_name, backend = True)
        if " -n " in f" {command} "
    ]


BACKEND_TESTS = Path(__file__).resolve().parents[2] / "studio" / "backend" / "tests"
_CLOCKS = ("monotonic", "perf_counter", "process_time", "time")
_CLOCK_CALL = re.compile(rf"\.\s*(?:{'|'.join(_CLOCKS)})\s*\(")


# Scan hits a human has read and found benign: sandwiches (`before <= t <= after`), poll
# deadlines, and sentinels. Keyed on the enclosing function, not a line number.
BENIGN_TIMING = {
    ("test_media_auto_switch.py", "_until"),
    ("test_openai_auto_switch.py", "test_any_finished_download_drops_the_resolver_cache"),
    # A 600-second expiry vs the wall clock; late reads cannot make it false.
    (
        "test_openai_codex_subscription.py",
        "test_account_claim_and_token_response_are_validated_without_returning_raw_body",
    ),
    # A precondition: the snapshot is back-dated past the TTL, so descheduling only ages it more.
    (
        "test_account_local_model_resolver.py",
        "test_a_warm_scan_queues_behind_another_accounts_scan",
    ),
    # A poll deadline with a 30s budget.
    ("test_gpu_query_cache.py", "wait_for_call"),
    # A 5 s poll deadline for a request to reach the admission queue: descheduling only delays the poll.
    ("test_anthropic_admission.py", "_until_queued"),
    # A 120 s poll deadline for the video generate job to go idle: descheduling only delays the poll.
    ("test_video_batch.py", "_wait_idle"),
    ("test_video_batch_ltx25.py", "_wait_idle"),
    # 60 s poll deadlines for the idle-time compile to finish: descheduling only delays the poll.
    ("test_video_batch_resident_compile.py", "_wait"),
    ("test_video_batch_resident_compile.py", "_wait_ready"),
}


def _reads_a_clock(node: ast.AST) -> bool:
    return any(
        isinstance(inner, ast.Call) and getattr(inner.func, "attr", "") in _CLOCKS
        for inner in ast.walk(node)
    )


def _calls_a_helper(node: ast.AST, helpers: set) -> bool:
    return any(
        isinstance(inner, ast.Call) and getattr(inner.func, "id", None) in helpers
        for inner in ast.walk(node)
    )


def _timing_helpers(tree: ast.AST) -> set:
    """A function counts if it returns any value containing its own timed names; run to a fixpoint."""
    functions = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    helpers: set = set()
    while True:
        grown = False
        for node in functions:
            if node.name in helpers:
                continue
            # A wrapper only counts as timed once `base` is known from an earlier pass.
            local = _timed_names(node, helpers)
            for inner in ast.walk(node):
                if not isinstance(inner, ast.Return) or inner.value is None:
                    continue
                if _is_timed(inner.value, local, helpers):
                    helpers.add(node.name)
                    grown = True
                    break
        if not grown:
            return helpers


def _timed_names(tree: ast.AST, helpers: set = frozenset()) -> set:
    """Clock-holding names count as timed even when they hold a bare instant, not only a difference."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and (
            _reads_a_clock(node.value) or _calls_a_helper(node.value, helpers)
        ):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("append", "add", "insert") and _reads_a_clock(node):
                holder = node.func.value
                if isinstance(holder, ast.Name):
                    names.add(holder.id)
    return names


def _is_timed(node: ast.AST, names: set, helpers: set) -> bool:
    """A duration however spelled: a timed name, an inline clock difference, or a helper returning one."""
    for inner in ast.walk(node):
        if isinstance(inner, ast.Name) and inner.id in names:
            return True
        if isinstance(inner, ast.Call):
            if getattr(inner.func, "attr", "") in _CLOCKS:
                return True
            if getattr(inner.func, "id", None) in helpers:
                return True
    return False


def _is_clock_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and getattr(node.func, "attr", "") in _CLOCKS


def _allowance(node: ast.AST, holder: ast.AST | None) -> float | None:
    """Seconds a deadline (`clock() + 240`, inline or by name) allows from now; None if it is not one.

    `clock() < deadline` is then the absolute bound `elapsed < 240`. Of several values the smallest counts."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        for clock, extra in ((node.left, node.right), (node.right, node.left)):
            if _is_clock_call(clock) and isinstance(extra, ast.Constant):
                return extra.value if isinstance(extra.value, (int, float)) else None
        return None
    if not isinstance(node, ast.Name) or holder is None:
        return None
    stored = [
        inner
        for inner in ast.walk(holder)
        if (isinstance(inner, ast.arg) and inner.arg == node.id)
        or (
            isinstance(inner, ast.Name) and inner.id == node.id and isinstance(inner.ctx, ast.Store)
        )
    ]
    values = [
        _allowance(inner.value, None)
        for inner in ast.walk(holder)
        if isinstance(inner, ast.Assign)
        and len(inner.targets) == 1
        and getattr(inner.targets[0], "id", None) == node.id
    ]
    # Set in any other way (a loop, a parameter, `+=`): unknown, so it stays one duration against another.
    if not values or len(values) != len(stored) or None in values:
        return None
    return min(values)


_FRAGILE_CACHE: dict = {}


def _fragile_timing_asserts(path: Path) -> list:
    """Scheduler-sensitive: absolute bounds at or below TIGHT_BOUND_S, or one duration vs another."""
    source = path.read_text(encoding = "utf-8", errors = "replace")
    # A finding needs a clock call somewhere in the file, and most files have none.
    if not _CLOCK_CALL.search(source):
        return []
    key = (str(path.resolve()), source)
    cached = _FRAGILE_CACHE.get(key)
    if cached is not None:
        return list(cached)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        _FRAGILE_CACHE[key] = []
        return []
    helpers = _timing_helpers(tree)
    names = _timed_names(tree, helpers)
    enclosing = {}
    for holder in ast.walk(tree):
        if isinstance(holder, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(holder):
                enclosing.setdefault(inner, holder)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        holder = enclosing.get(node)
        where = holder.name if holder is not None else "<module>"
        if (path.name, where) in BENIGN_TIMING:
            continue
        for cmp_node in ast.walk(node.test):
            if not isinstance(cmp_node, ast.Compare):
                continue
            # Every adjacent pair: a chained `0.3 <= elapsed < 2.0` starts with a literal.
            operands = [cmp_node.left, *cmp_node.comparators]
            for index, op in enumerate(cmp_node.ops):
                lower, upper = operands[index], operands[index + 1]
                if isinstance(op, (ast.Gt, ast.GtE)):
                    lower, upper = upper, lower
                elif not isinstance(op, (ast.Lt, ast.LtE)):
                    continue
                if not _is_timed(lower, names, helpers):
                    continue
                allowed = _allowance(upper, holder) if _is_clock_call(lower) else None
                if allowed is not None:
                    if allowed <= TIGHT_BOUND_S:
                        found.append(f"{path.name}:{node.lineno} deadline of {allowed}")
                elif _is_timed(upper, names, helpers):
                    found.append(f"{path.name}:{node.lineno} one duration against another")
                elif isinstance(upper, ast.Constant) and isinstance(upper.value, (int, float)):
                    if upper.value <= TIGHT_BOUND_S:
                        found.append(f"{path.name}:{node.lineno} duration < {upper.value}")
    _FRAGILE_CACHE[key] = found
    return list(found)


@pytest.mark.parametrize("path, reason", ISOLATED, ids = [p for p, _ in ISOLATED])
def test_an_isolated_path_is_ignored_by_every_parallel_pytest_run(path, reason):
    for command in _pytest_commands():
        if " -n " not in f" {command} " or not _over_the_repo_tests(command):
            continue
        assert not _collects(command, path), (
            f"{path} ({reason}) is collected by a parallel pytest run, so it shares four "
            f"workers on the runner's four vCPUs: {command}"
        )


@pytest.mark.parametrize("path, reason", ISOLATED, ids = [p for p, _ in ISOLATED])
def test_an_isolated_path_still_runs_in_a_serial_step(path, reason):
    """Ignoring it is half the change. Without this, the tests silently stop running."""
    serial = [
        command
        for command in _pytest_commands()
        if " -n " not in f" {command} "
        and re.search(rf"(?<![\w/]){re.escape(path)}(?![\w/])", command)
    ]
    assert serial, (
        f"{path} is ignored from the parallel run ({reason}) and no serial pytest step runs "
        f"it, so it runs nowhere while the job stays green."
    )


def test_the_command_scan_sees_the_parallel_run_and_the_serial_steps():
    """Pin the parser: a scan that matched nothing would pass both tests above."""
    commands = _pytest_commands()
    parallel = [command for command in commands if " -n " in f" {command} "]
    # From the matrices, so a shard split needs no edit here; the scan must still find every one.
    shards = sum(len(_entries(job_name)) for job_name in REPO_JOBS)
    assert shards > 2, shards
    whole = ("studio-cross-tests", "studio-contract-tests", "studio-installer-tests")
    shards += len(whole)
    cells = len(_entries("pytest"))
    assert cells > 2, cells
    backend_steps = [command for command in _backend_parallel() if not _over_the_backend(command)]
    assert len(parallel) == shards + cells + len(backend_steps) + 1, (
        f"expected {shards + cells + 1 + len(backend_steps)} parallel pytest runs, {cells} shards of the "
        f"backend matrix, {len(backend_steps)} backend steps with their own file list, {shards} "
        f"repo-root runs and cp-floor-pins' one, got {parallel}. If a job stopped running in "
        f"parallel, say so here rather than letting this scan quietly cover fewer runs."
    )
    root = [command for command in parallel if _over_the_repo_tests(command)]
    assert len(root) == shards, (
        f"expected the {shards} repo-root runs, got {root}. The isolation checks above apply "
        f"to those, and a scan that matched none of them would pass on nothing."
    )
    backend = [command for command in parallel if _over_the_backend(command)]
    # Two in studio-cross-tests-ci.yml, and the narrowed run of a shard.
    assert len(backend_steps) == 3, backend_steps
    assert len(backend) == cells, (
        f"expected the {cells} backend shards, got {backend}. Same reason: the backend "
        f"isolation checks apply to those."
    )
    # The two jobs' sets must be disjoint or each job's isolation rules apply to the other.
    assert not set(root) & set(
        backend
    ), f"a command reads as belonging to both jobs: {set(root) & set(backend)}"
    floor = _commands_in("cp-floor-pins")
    assert len(floor) == 1 and floor[0] in parallel, floor
    assert not any(_collects(floor[0], path) for path, _ in ISOLATED), floor
    assert set(_backend_parallel()) == set(backend) | set(backend_steps)
    assert not set(root) & set(backend_steps), set(root) & set(backend_steps)
    assert len(parallel) == len(root) + len(backend) + len(backend_steps) + len(floor), (
        f"a parallel run belongs to no job this file checks, so nothing below checks it: "
        f"{[command for command in parallel if command not in root + backend + backend_steps + floor]}"
    )
    # Line joins and matrix substitution must be resolved, or a command has no paths.
    assert all("${{" not in command for command in root + backend)
    assert any("--ignore=" in command for command in root)
    assert {command for command in root} == set(root), "a shard selection appears twice"
    assert len(set(backend)) == cells, "a backend shard selection appears twice"
    assert any(_collects(command, "tests/test_account_contract.py") for command in backend)
    assert any(_collects(command, "tests/test_model_registry.py") for command in root)
    assert len(commands) > 1, "no serial pytest steps found; the ignore checks cannot fail"


def test_the_backend_matrix_still_runs_in_parallel():
    """Asserts every backend pytest step keeps -n, since dropping it only makes CI slower with no signal."""
    backend = [command for command in _pytest_commands() if _over_the_backend(command)]
    assert backend, "the backend matrix pytest step is gone or was renamed past this scan"
    for command in backend:
        assert " -n " in f" {command} ", (
            f"a backend matrix shard is running serially again, which costs about 17 "
            f"minutes on every pull request and every push to main: {command}"
        )


@pytest.mark.parametrize("path, reason", BACKEND_ISOLATED, ids = [p for p, _ in BACKEND_ISOLATED])
def test_a_backend_isolated_path_is_ignored_by_the_parallel_run(path, reason):
    """Relative timing breaks under four workers on four vCPUs, so isolated files stay out of -n runs."""
    parallel = _backend_parallel()
    assert any(
        _over_the_backend(command) for command in parallel
    ), "the backend parallel run is gone or was renamed past this scan"
    # Asked of every shard as "does it reach the path", not "does it spell this --ignore".
    for command in parallel:
        assert not _collects(command, path), (
            f"{path} ({reason}) is back in a backend parallel run, where its measurements "
            f"compare a descheduled worker against an undescheduled one: {command}"
        )


@pytest.mark.parametrize("path, reason", BACKEND_ISOLATED, ids = [p for p, _ in BACKEND_ISOLATED])
def test_a_backend_isolated_path_still_runs_serially(path, reason):
    """Ignoring it is half the change; without this it runs nowhere and the job is green."""
    serial = [
        command
        for command in _pytest_commands()
        if " -n " not in f" {command} "
        and re.search(rf"(?<![\w/]){re.escape(path)}(?![\w/])", command)
    ]
    assert serial, (
        f"{path} is ignored from the backend parallel run ({reason}) and no serial step "
        f"runs it, so it runs nowhere while the job stays green."
    )


def test_every_tight_elapsed_bound_is_isolated():
    """Every file with a tight elapsed bound must be in BACKEND_ISOLATED, found by scanning, not review."""
    isolated = {path for path, _ in BACKEND_ISOLATED}
    stray = {}
    for path in sorted(BACKEND_TESTS.glob("*.py")):
        bounds = _fragile_timing_asserts(path)
        if bounds and f"tests/{path.name}" not in isolated:
            stray[path.name] = bounds
    assert not stray, (
        f"these backend tests compare clock-derived values and still run under -n 4, "
        f"where four workers share four vCPUs: {stray}.\n"
        f"\n"
        f"Three ways out, in the order worth trying:\n"
        f"  1. If it is a PERFORMANCE claim -- one measurement against another, or an "
        f"absolute bound at or below {TIGHT_BOUND_S}s -- add the file to "
        f"BACKEND_ISOLATED and to BOTH halves of studio-backend-ci.yml: the --ignore on "
        f"the parallel run and the serial step that reruns it.\n"
        f"  2. If descheduling cannot falsify it, add (file, enclosing function) to "
        f"BENIGN_TIMING with a one-line reason. A sandwich (`before <= x <= after`), a "
        f"poll deadline the scan cannot read, and a sentinel comparison are all already there. This net is "
        f"cast wide on purpose, so landing here does not mean the test is wrong.\n"
        f"  3. If it is an absolute bound that is simply too tight, give it enough "
        f"headroom to survive being descheduled."
    )


def test_the_scan_finds_all_three_shapes(tmp_path):
    """Each timing shape is tested on a synthetic file, since an empty scan would pass vacuously."""
    shapes = {
        "assigned name": (
            "import time\n"
            "def test_x():\n"
            "    started = time.monotonic()\n"
            "    work()\n"
            "    elapsed = time.monotonic() - started\n"
            "    assert elapsed < 0.05\n"
        ),
        "inline difference": (
            "import time\n"
            "def test_x():\n"
            "    started = time.monotonic()\n"
            "    work()\n"
            "    assert time.monotonic() - started < 0.05\n"
        ),
        "helper, relative": (
            "import time\n"
            "def _elapsed(fn):\n"
            "    started = time.perf_counter()\n"
            "    fn()\n"
            "    return time.perf_counter() - started\n"
            "def test_x():\n"
            "    assert _elapsed(big) < 8 * _elapsed(small)\n"
        ),
    }
    for label, source in shapes.items():
        sample = tmp_path / f"test_{label.replace(' ', '_').replace(',', '')}.py"
        sample.write_text(source, encoding = "utf-8")
        assert _fragile_timing_asserts(sample), (
            f"the scan does not recognise the {label} shape, so a test written that way "
            "could carry a 50ms bound into the -n 4 run unnoticed"
        )

    # Quiet on a bound with headroom, or every anti-hang ceiling goes serial.
    roomy = tmp_path / "test_roomy.py"
    roomy.write_text(
        "import time\n"
        "def test_x():\n"
        "    started = time.monotonic()\n"
        "    work()\n"
        "    elapsed = time.monotonic() - started\n"
        "    assert elapsed < 30.0\n",
        encoding = "utf-8",
    )
    assert not _fragile_timing_asserts(roomy), _fragile_timing_asserts(roomy)

    # A deadline is read as the seconds it allows; one set in any other way stays a comparison of durations.
    deadlines = {
        "roomy, by name": (
            "    deadline = time.monotonic() + 240\n",
            "time.monotonic() < deadline",
            False,
        ),
        "roomy, other way round": (
            "    end = time.monotonic() + 9\n",
            "ready() and end > time.monotonic()",
            False,
        ),
        "tight": ("    deadline = time.monotonic() + 0.05\n", "time.monotonic() < deadline", True),
        "tight after roomy": (
            "    deadline = time.monotonic() + 240\n    deadline = time.monotonic() + 0.05\n",
            "time.monotonic() < deadline",
            True,
        ),
        "shortened later": (
            "    deadline = time.monotonic() + 240\n    deadline -= 239.99\n",
            "time.monotonic() < deadline",
            True,
        ),
        "from a measurement": (
            "    deadline = time.monotonic() + small\n",
            "time.monotonic() < deadline",
            True,
        ),
        "from a parameter": (
            "    deadline = time.monotonic() + 240\n"
            "    def wait(deadline):\n"
            "        assert time.monotonic() < deadline\n"
            "    wait(time.monotonic() + 0.05)\n",
            "deadline",
            True,
        ),
        "a stored reading": (
            "    done = time.monotonic()\n    deadline = time.monotonic() + 240\n",
            "done < deadline",
            True,
        ),
    }
    for label, (setup, check, fragile) in deadlines.items():
        sample = tmp_path / f"test_deadline_{re.sub('[^a-z]+', '_', label)}.py"
        sample.write_text(
            f"import time\ndef test_x():\n{setup}    work()\n    assert {check}\n", encoding = "utf-8"
        )
        assert bool(_fragile_timing_asserts(sample)) is fragile, label

    # Nothing about the live suite: cleaning the last offender must not fail this.


def test_an_isolated_file_never_shadows_an_installed_library_with_a_stub():
    """Stubs stand in only for MISSING libraries: setdefault shadows an installed one not yet imported."""
    offenders = {}
    for name, _reason in BACKEND_ISOLATED:
        path = BACKEND_TESTS / Path(name).name
        tree = ast.parse(path.read_text(encoding = "utf-8"))
        stubbed = {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and _installs_into_sys_modules(node)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        }
        stubbed |= _assigned_into_sys_modules(tree)
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        for stub in sorted(stubbed - imported):
            if _is_installed(stub):
                offenders.setdefault(path.name, []).append(stub)
    assert not offenders, (
        f"these files run in the serial step and install a stub over a library that IS "
        f"installed, without first trying to import it: {offenders}.\n"
        f"\n"
        f"Wrap the install in `try: import <name>` / `except ImportError:` the way "
        f"test_llama_cpp_placement.py does. setdefault is not that guard: sys.modules is "
        f"what has been imported, not what is available, so the stub wins whenever this "
        f"module is collected first and shadows the real library for the whole session. "
        f"That is decisive here precisely because the step collects ten files, so there "
        f"is no longer an unrelated module importing the real one first."
    )


def _installs_into_sys_modules(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "setdefault"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "modules"
    )


def _assigned_into_sys_modules(tree: ast.AST) -> set:
    """`sys.modules["name"] = stub`, the other spelling."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "modules"
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                names.add(target.slice.value)
    return names


def _is_repo_module(name: str) -> bool:
    """Whether studio/backend itself provides this name, which a stub may deliberately replace."""
    return (BACKEND_TESTS.parent / name).is_dir() or (BACKEND_TESTS.parent / f"{name}.py").is_file()


def _is_installed(name: str) -> bool:
    """Repo names win over importlib: pytest can put studio/backend on sys.path, making them resolve."""
    if _is_repo_module(name):
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
