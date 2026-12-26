# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""UI parity across the arms of a studiobench A/B: does the PR change what is on screen?

The performance question and the parity question are the same experiment run once. studiobench
already drives both arms through the same eighteen scripted actions against a byte-identical
seeded thread inside one session, so at the close of every action the two DOMs are supposed to
agree. This reads the digests taken there and reports, per action, whether they did.

WHAT A MISMATCH MEANS, AND WHAT IT DOES NOT. A differing digest is not automatically a defect and
is never reported as one. Three things produce it:

  a real UI change      the PR renders something different. This is the finding.
  a volatile the
  normaliser missed     a generated id, a rendered duration, a backend-minted record id. The fix
                        is in parity.js, and until it is fixed the reading is noise. The first
                        null control this tool ever ran failed on all eighteen actions for exactly
                        one such volatile. `sweep/parity_null_control.py --hunt`, over a null
                        control recorded with `--parity-raw`, prints the exact bytes that moved,
                        which is the only way to tell this case from a real change without
                        guessing. Run it before believing a wall of red.
  a legitimately
  divergent action      `stop_generation` stops a live stream, so how much text arrived before the
                        stop differs between two runs of ANY build.

So the output separates STABLE actions, where a mismatch is a genuine signal, from actions that
are expected to vary. A tool that reported all eighteen equally would be ignored within a day.

WHAT A PASS DOES NOT MEAN. The digest is a serialisation of the DOM. It cannot see CSS coming from
a stylesheet, computed layout, colour, typography, images or canvas pixels. `scene/parity.js`
states the full list at the top of the file, and the bounded computed-style probe reported here
covers three properties on a few dozen elements, no more. "18 actions, 0 differences" is not
"the UI is pixel-identical", and quoting it as that is the misreading this paragraph exists to
prevent.

THE THIRD OUTCOME. An action whose digest could not be captured on one side is NOT COMPARABLE, and
it is counted and printed as its own outcome rather than folded into the passes. An action that
was never measured and an action that matched produce the same silence otherwise, and telling them
apart is the entire difference between an instrument and a decoration.

    python -m tests.studio.studiobench.sweep.ui_parity outputs/mine
    python -m tests.studio.studiobench.sweep.ui_parity --null outputs/null outputs/mine
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tests.studio.studiobench.analysis import behaviour as B  # noqa: E402
from tests.studio.studiobench.analysis import parity as P  # noqa: E402
from tests.studio.studiobench.runtime.ab import gate_detail_is_unmeasured  # noqa: E402
from tests.studio.studiobench.scoring.from_payload import (  # noqa: E402
    ATTEMPT_ROW_TYPES,
    latest_attempt_rows,
)

UNSTABLE_ACTIONS = frozenset(P.UNSTABLE_ACTIONS)

# Literal strings, not imports: payloads may come from other checkouts.
WINDOWED_GATE = "windowed_readiness:"
MODE_WINDOWED = "windowed"

COMPLETENESS_GATE = "thread_complete"

FOLLOW_GATE = "follows_the_stream"

INVALIDATING_GATES: tuple[str, ...] = (COMPLETENESS_GATE, FOLLOW_GATE)

_GATE_LABEL: dict[str, str] = {
    COMPLETENESS_GATE: "completeness",
    FOLLOW_GATE: "stream-follow",
}
_GATE_REASON: dict[str, str] = {
    COMPLETENESS_GATE: "the arm is not holding the whole conversation",
    FOLLOW_GATE: "the arm stopped following the streamed reply",
}

WINDOWED = "windowed"
STRUCTURAL = "structural"

ARMS = ("base", "treatment")


class Outcome(int):
    compared: frozenset[tuple[str, str, str]]
    seen: frozenset[tuple[str, str, str]]

    def __new__(
        cls,
        rc: int,
        compared: frozenset[tuple[str, str, str]] = frozenset(),
        seen: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> "Outcome":
        self = super().__new__(cls, rc)
        self.compared = compared
        self.seen = seen
        return self

    @property
    def total(self) -> int:
        return len(self.seen)


def _floored(
    worst: int, compared: dict[str, set[tuple]], seen: dict[str, set[tuple]], min_compared: int
) -> int:
    for pattern in sorted(compared):
        shortfall = coverage_shortfall(
            len(compared[pattern]), len(seen.get(pattern) or ()), min_compared
        )
        if not shortfall:
            continue
        print(f"\n  {pattern}: {shortfall}")
        worst = max(worst, 3)
    return worst


def _keys(results: list[tuple]) -> frozenset[tuple[str, str, str]]:
    return frozenset((action, shard, cell) for action, shard, cell, _r in results)


def coverage_shortfall(scored: int, of_pairs: int, min_compared: int) -> str:
    """The TOO LITTLE COMPARED message, or `""`. One rule, one wording, three call sites.

    NOT a detection threshold. This is the "did the film actually run" floor, and it is the
    thing that replaces a slot-budget liveness gate for a job that reads no timings: a
    missed slot costs COVERAGE, and coverage is what has to be defended, not punctuality.
    Healthy runs measured here compared 22, 25 and 26 of 32 scheduled pairs; a payload
    mutated until 24 slots were missed compared 9 and still produced a correct verdict, so
    the floor sits between "lost some to a slow machine" and "did not run the film".
    """
    if not min_compared or scored >= min_compared:
        return ""
    return (
        f"TOO LITTLE COMPARED: {scored} of {of_pairs} pair(s) carry a verdict, "
        f"below the floor of {min_compared}. A run that compared almost nothing passes"
        f"\n  trivially, and this is that run. Nothing below is a pass."
    )


def rows(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding = "utf-8").splitlines() if line.strip()
    ]


def arm_of(cell_id: str) -> str:
    return "treatment" if ".treatment." in cell_id else "base"


def rung_of(cell_id: str) -> str:
    """A null control is its own output directory, so floors are scoped by rung."""
    return cell_id.split(".", 1)[0]


def incomplete_cells(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in paths:
        payload = rows(path)
        winner: dict[str, Any] = {}
        for r in payload:
            if r.get("row_type") in ATTEMPT_ROW_TYPES and r.get("cell_id") is not None:
                winner[str(r.get("cell_id"))] = r.get("session_id")
        for r in payload:
            if r.get("row_type") != "gate" or r.get("passed") is not False:
                continue
            name = str(r.get("name") or "")
            if name not in INVALIDATING_GATES:
                continue
            cid = str(r.get("cell_id") or "")
            if not cid:
                continue
            keep = winner.get(cid)
            if keep is not None and r.get("session_id") not in (None, keep):
                continue
            detail = r.get("detail") if isinstance(r.get("detail"), dict) else {}
            if gate_detail_is_unmeasured(detail):
                continue
            if cid in out:
                continue
            out[cid] = (
                f"cell {cid} FAILED its {_GATE_LABEL[name]} gate: "
                f"{detail.get('reason') or detail.get('coverage_reason') or _GATE_REASON[name]}"
            )
    return out


def _refused(sides: dict) -> str:
    for _label, row in sorted(sides.items()):
        why = row.get("_incomplete")
        if why:
            return why
    return ""


def collect(
    paths: list[Path],
    select: Optional[set] = None,
    require_complete: bool = False,
) -> dict:
    """Rung and session stay in the key, or rungs overwrite and sessions mix."""
    out: dict[tuple, dict] = collections.defaultdict(dict)
    attempted = missing = 0
    dropped_incomplete = 0
    no_cell_rows = 0
    for path in paths:
        shard = path.parent.name
        gate_failures = incomplete_cells([path])
        raw_rows = rows(path)
        kept_rows = latest_attempt_rows(raw_rows)
        completed = {
            r.get("cell_id")
            for r in kept_rows
            if r.get("row_type") == "cell" and r.get("completed")
        }
        has_cell_rows = any(r.get("row_type") == "cell" for r in raw_rows)
        if not has_cell_rows:
            no_cell_rows += 1
        for r in kept_rows:
            if r.get("row_type") != "action":
                continue
            cid = r.get("cell_id") or ""
            rep = cid.rsplit(".", 1)[-1]
            sid = str(r.get("session_id") or "")
            key = (shard, rung_of(cid), rep, sid, r.get("action"))
            if select is not None and key not in select:
                continue
            if require_complete and has_cell_rows and r.get("cell_id") not in completed:
                dropped_incomplete += 1
                continue
            parity = r.get("parity")
            if isinstance(parity, dict) and parity.get("parity_attempted"):
                attempted += 1
            else:
                missing += 1
            if cid in gate_failures:
                r = dict(r)
                r["_incomplete"] = gate_failures[cid]
            out[key][arm_of(cid)] = r
    return {
        "pairs": out,
        "attempted": attempted,
        "missing": missing,
        "incomplete": dropped_incomplete,
        "shards_without_cell_rows": no_cell_rows,
    }


def declared_windowed(
    paths: list[Path],
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    cells: dict[tuple[str, str], str] = {}
    arms: dict[tuple[str, str], str] = {}
    for path in paths:
        shard = path.parent.name
        for r in rows(path):
            kind = r.get("row_type")
            if kind == "gate":
                name = str(r.get("name") or "")
                if name.startswith(WINDOWED_GATE):
                    arm = name[len(WINDOWED_GATE) :] or "?"
                    arms[(shard, arm)] = (
                        f"the run declared the {arm} arm windowed (gate row {name})"
                    )
            elif kind == "cell":
                readiness = r.get("readiness")
                mode = readiness.get("mode") if isinstance(readiness, dict) else None
                if mode == MODE_WINDOWED:
                    cid = str(r.get("cell_id") or "")
                    cells[(shard, cid)] = f"cell {cid} was admitted by the WINDOWED readiness gate"
    return cells, arms


def _mount_measured(parity: Optional[dict]) -> bool:
    """A 0 thread_total measured nothing; the treatment could be scored structurally."""
    if not isinstance(parity, dict) or not parity.get("parity_attempted"):
        return False
    mounted, total = parity.get("mounted_messages"), parity.get("thread_total")
    if not isinstance(mounted, int) or not isinstance(total, int):
        return False
    return total > 0


def _cell_id_for(sides: dict, arm: str) -> str:
    row = sides.get(arm)
    if isinstance(row, dict) and row.get("cell_id"):
        return str(row["cell_id"])
    for other in sides.values():
        parts = str(other.get("cell_id") or "").split(".")
        if len(parts) >= 3:
            parts[1] = arm
            return ".".join(parts)
    return ""


def decide_modes(paths: list[Path]) -> dict[tuple, tuple[str, str]]:
    """Declared windowing applies only to unmeasured pairs, e.g. when the slot was missed."""
    cells, arms = declared_windowed(paths)
    decided: dict[tuple, tuple[str, str]] = {}
    for key, sides in collect(paths)["pairs"].items():
        for _label, row in sorted(sides.items()):
            parity = row.get("parity")
            if P.windowed_mount(parity):
                decided[key] = (
                    WINDOWED,
                    f"{row.get('cell_id')} / {row.get('action')} mounted "
                    f"{parity.get('mounted_messages')} of {parity.get('thread_total')} messages",
                )
                break
        if key in decided:
            continue
        if len(sides) == 2 and all(_mount_measured(r.get("parity")) for r in sides.values()):
            decided[key] = (STRUCTURAL, "")
            continue
        why = ""
        shard = key[0]
        for label in ARMS:
            cid = _cell_id_for(sides, label)
            why = (cells.get((shard, cid)) if cid else "") or arms.get((shard, label)) or ""
            if why:
                break
        decided[key] = (
            (
                WINDOWED,
                f"DECLARED, not measured: {why}, and this pair carries no usable mount "
                "measurement on at least one arm",
            )
            if why
            else (STRUCTURAL, "")
        )
    return decided


def any_windowed(paths: list[Path]) -> Optional[str]:
    for _key, (mode, why) in sorted(decide_modes(paths).items()):
        if mode == WINDOWED:
            return why
    return None


def build_differences(results: list[tuple], min_reps: int) -> dict[str, list[tuple]]:
    one_sided: list[tuple] = []
    racy: list[tuple] = []
    expect_bad: list[tuple] = []
    for action, shard, cell, r in results:
        if r.get("one_sided"):
            entry = (action, shard, cell, [r.get("idle_detail") or ""], r["one_sided"])
            if P.racy_execution(action, r.get("idle_reason") or ""):
                racy.append(entry)
            else:
                one_sided.append(entry)
        if r.get("expect_regressed"):
            expect_bad.append(
                (action, shard, cell, [r.get("expect_reason") or ""], r["expect_regressed"])
            )
    firm_one, weak_one = corroborated(one_sided, min_reps)
    firm_expect, weak_expect = corroborated(expect_bad, min_reps)
    return {
        "one_sided": firm_one,
        "one_sided_weak": weak_one,
        "one_sided_racy": racy,
        "expect": firm_expect,
        "expect_weak": weak_expect,
    }


def print_build_differences(found: dict[str, list[tuple]], min_reps: int) -> bool:
    if found["one_sided"]:
        print(
            "\n  RAN ON ONE ARM ONLY -- the action could be performed on one build and not the"
            "\n  other, which is the two builds behaving differently and leaves no capture to"
            "\n  differ:"
        )
        for action, shard, cell, why, *_dir in found["one_sided"]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")
    if found["expect"]:
        print(
            "\n  THE ACTION'S OWN ASSERTION FAILED ON ONE ARM -- it ran on both and did its job"
            "\n  on only one, in every repetition. The captures can agree and still be a reading"
            "\n  of a control that stopped working:"
        )
        for action, shard, cell, why, *_dir in found["expect"]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")
    for key, what in (
        ("one_sided_weak", "one-arm execution"),
        ("expect_weak", "assertion failure"),
    ):
        if found[key]:
            print(
                f"\n  UNCORROBORATED {what} -- in fewer than {min_reps} repetitions, or on "
                f"opposite arms;\n  reported, not counted:"
            )
            for action, shard, cell, why, *_dir in found[key]:
                print(f"    {action:<26} {shard} {cell}: {why[0]}")
    if found["one_sided_racy"]:
        names = sorted({a for a, _s, _c, _w, *_d in found["one_sided_racy"]})
        print(
            f"\n  (reported, not counted) {len(found['one_sided_racy'])} one-arm execution(s) whose "
            f"recorded reason is a lost race rather than a missing control: {', '.join(names)}"
        )
    return bool(found["one_sided"] or found["expect"])


def behaviour_report(
    paths: list[Path],
    label: str,
    windowed: bool = True,
    select: Optional[set] = None,
    min_reps: int = 1,
) -> Outcome:
    got = collect(paths, select)
    results = []
    for (shard, rung, rep, sid, action), sides in sorted(got["pairs"].items()):
        cell = f"{rung} {rep}"
        if "base" not in sides or "treatment" not in sides:
            results.append(
                (
                    action,
                    shard,
                    cell,
                    {
                        "verdict": P.NOT_COMPARABLE,
                        "reason": f"only the {next(iter(sides))} arm recorded this action",
                        "checks": [],
                    },
                )
            )
            continue
        why = _refused(sides)
        if why:
            results.append(
                (action, shard, cell, {"verdict": P.NOT_COMPARABLE, "reason": why, "checks": []})
            )
            continue
        out = B.compare_behaviour(sides["base"], sides["treatment"])
        idle_ = P.execution_verdict(sides["base"], sides["treatment"])
        out["one_sided"] = (idle_ or {}).get("one_sided") or ""
        out["idle_reason"] = (idle_ or {}).get("idle_reason") or ""
        out["idle_detail"] = (idle_ or {}).get("reason") or ""
        out["expect_regressed"], out["expect_reason"] = P.expect_regression(
            sides["base"], sides["treatment"]
        )
        results.append((action, shard, cell, out))

    print(f"\n{label}  (BEHAVIOURAL MODE)")
    print(f"  CLAIM: {P.CLAIM_BEHAVIOURAL}.")
    print(f"  POLICY: {P.behaviour_policy(B.MIN_CLIPBOARD_COVERAGE, B.MAX_CLIPBOARD_COVERAGE)}.")
    if windowed:
        print(
            "  One arm of this payload mounts a window of the thread, so the structural DOM digest"
            "\n  is NOT APPLICABLE: it compares what is on screen, and this arm changes what is on"
            "\n  screen by design. It would report a difference on every action and prove nothing."
        )
    else:
        print(
            "  NEITHER arm of this payload mounts a window; behavioural mode was FORCED. The"
            "\n  structural digest would have been applicable here and was not run, so nothing"
            "\n  below says anything about whether the mounted messages render identically."
        )
    print(
        "  What is scored is the scroll extent plus the behaviours a windowed mount breaks first.\n"
        "  WHAT IS NOT BEING ASKED: whether the mounted messages render identically. An arm that\n"
        "  passes everything below can still have changed how a message looks."
    )
    if not results:
        print("  NO ACTION DATA in this payload.")
        return Outcome(2)

    broken, unchecked, idle, blind = [], [], [], []
    compared: set[tuple[str, str, str]] = set()
    matched = 0
    for action, shard, cell, r in results:
        verdict = r["verdict"]
        if verdict == B.BROKEN:
            broken.append((action, shard, cell, r))
            compared.add((action, shard, cell))
        elif verdict == P.MATCH:
            matched += 1
            compared.add((action, shard, cell))
        elif verdict == P.NOT_EXERCISED:
            idle.append((action, shard, cell, r))
        elif verdict == P.NOT_COMPARABLE:
            blind.append((action, shard, cell, r))
        else:
            unchecked.append((action, shard, cell, r))
    found = build_differences(results, min_reps)

    print(f"\n  {len(results)} action pairs across {len(paths)} shard(s)")
    print(f"  invariants held:            {matched}")
    print(f"  INVARIANTS BROKEN:          {len(broken)}")
    print(f"  UNCHECKED:                  {len(unchecked)}  (no invariant declared; not a pass)")
    print(f"  NOT COMPARABLE:             {len(blind)}")
    print(f"  NOT EXERCISED:              {len(idle)}  (the action did not run; not coverage)")

    if broken:
        print("\n  BEHAVIOURAL INVARIANTS BROKEN -- these are user-visible, not measurement noise:")
        for action, shard, cell, r in broken:
            print(f"    {action:<26} {shard} {cell}: {r['reason']}")
    else:
        print("\n  Every declared behavioural invariant held on both arms.")
    build_failed = print_build_differences(found, min_reps)

    if unchecked:
        names = sorted({a for a, _s, _c, _v in unchecked})
        print(
            f"\n  UNCHECKED -- {len(unchecked)} pair(s) over {len(names)} action(s) with no "
            f"declared invariant. These surfaces carry NO verdict on this arm:"
        )
        for name in names:
            print(f"    {name}")
    if blind:
        print("\n  NOT COMPARABLE:")
        for action, shard, cell, r in blind[:8]:
            print(f"    {action:<26} {shard} {cell}: {r['reason']}")
    if idle:
        names = sorted({a for a, _s, _c, _v in idle})
        print(f"\n  NOT EXERCISED: {', '.join(names)}")

    if matched == 0 and not broken:
        print(
            "\n  NOTHING WAS COMPARED. Not one behavioural invariant was evaluated on any pair, "
            "so this run carries no UI verdict -- neither a pass nor a failure. Treat it as an "
            "absent result and find out why the actions did not run."
        )
    if broken or build_failed:
        return Outcome(1, frozenset(compared), _keys(results))
    if matched == 0:
        return Outcome(2, frozenset(compared), _keys(results))
    return Outcome(0, frozenset(compared), _keys(results))


def visible_unstable_set(null_paths: list[Path] | None) -> frozenset[tuple[str, str]]:
    if not null_paths:
        return frozenset()
    # Finished cells only, or one match can reach min_observations.
    results, _got = compare_all_with(
        null_paths, P.compare_visible, "visible", require_complete = True
    )
    by_rung: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
    for action, _shard, cell, r in results:
        if r.get("_ran"):
            by_rung[rung_of_cell(cell)].append((action, r))
    out: set[tuple[str, str]] = set()
    for rung, pairs in by_rung.items():
        for action, row in P.derive_unstable(pairs).items():
            if row["unstable"]:
                out.add((rung, action))
    return frozenset(out)


def visible_report(
    paths: list[Path],
    label: str,
    unstable: frozenset[tuple[str, str]] = frozenset(),
    select: Optional[set] = None,
    min_reps: int = 1,
    declared_ui_change: bool = False,
) -> Outcome:
    results, _got = compare_all_with(paths, P.compare_visible, "visible", select)

    print(f"\n{label}  (VISIBLE-REGION MODE)")
    print(f"  CLAIM: {P.CLAIM_VISIBLE}.")
    print(f"  POLICY: {P.POLICY_BY_MODE['visible']}.")
    print(
        "  Off-screen differences are EXEMPT by policy and are not reported below. A message that\n"
        "  was visible for any part of the action is compared, in full, even if only partly on\n"
        "  screen. Messages are keyed by THREAD POSITION, so a windowed arm and a fully mounted\n"
        "  one are comparable."
    )
    if not results:
        print("  NO ACTION DATA in this payload.")
        return Outcome(2)

    found = build_differences(results, min_reps)
    compared: set[tuple[str, str, str]] = set()
    differing, unstable_bad, blind, idle, matched = [], [], [], [], 0
    residue = []
    for action, shard, cell, r in results:
        if r.get("not_digested"):
            residue.append((action, shard, cell, r))
        if not r.get("_ran"):
            idle.append((action, shard, cell, r))
        elif r["verdict"] == P.NOT_COMPARABLE:
            blind.append((action, shard, cell, r))
        elif r["verdict"] == P.DIFFER:
            noise = (rung_of_cell(cell), action) in unstable and not r.get("severe")
            (unstable_bad if noise else differing).append((action, shard, cell, r))
            compared.add((action, shard, cell))
        else:
            matched += 1
            compared.add((action, shard, cell))

    print(f"\n  {len(results)} action pairs across {len(paths)} shard(s)")
    print(f"  visible region matched:     {matched}")
    print(f"  VISIBLE DIFFERENCES:        {len(differing)}")
    print(
        f"  unstable actions differing: {len(unstable_bad)}  (differ against an identical build; "
        "not a verdict)"
    )
    print(f"  NOT COMPARABLE:             {len(blind)}  (never observed; not a pass)")
    print(f"  NOT EXERCISED:              {len(idle)}  (the action did not run; not coverage)")
    print(
        f"  visible but NOT DIGESTED:   {len(residue)}  (unmounted before the capture; no verdict "
        "covers them)"
    )

    if differing:
        print(
            "\n  DIFFERENCES INSIDE THE VIEWPORT -- the off-screen exemption does not cover these:"
        )
        for action, shard, cell, r in differing:
            print(f"    {action:<26} {shard} {cell}: {r['reason']}")
            for m in r.get("moved", [])[:4]:
                print(f"        {m}")
    elif matched:
        print(
            "\n  Every message that reached the viewport was identical on both arms.\n"
            "  Differences outside the viewport are not reported here and are exempt by policy;\n"
            "  run --mode digest for the thread-structure comparison, on screen and off, instead."
        )
    if blind:
        print("\n  NOT COMPARABLE -- these carry no verdict in either direction:")
        for action, shard, cell, r in blind[:8]:
            print(f"    {action:<26} {shard} {cell}: {r['reason']}")
    if residue:
        print(
            "\n  VISIBLE BUT NOT DIGESTED -- these messages were on screen during the action and "
            "had\n  been unmounted again before the capture, so nothing below covers them:"
        )
        for action, shard, cell, r in residue[:8]:
            print(f"    {action:<26} {shard} {cell}: ordinals {r.get('not_digested')[:8]}")
    if unstable_bad:
        names = sorted({a for a, _s, _c, _v in unstable_bad})
        print(
            f"\n  (reported, not counted) {len(unstable_bad)} pair(s) over {len(names)} action(s) "
            f"whose visible region differs between two runs of the SAME build: {', '.join(names)}"
        )
    if idle:
        names = sorted({a for a, _s, _c, _v in idle})
        print(f"\n  NOT EXERCISED: {', '.join(names)}")
    if not unstable:
        print(
            "\n  NO FLOOR WAS MEASURED. Pass --null OUTDIR of a base-vs-base run: an identical\n"
            "  pair of builds has been observed differing on 13 of 64 pairs inside the viewport,\n"
            "  so an unfloored count here can rank a real arm below two copies of the same build."
        )
    else:
        keys = sorted(unstable)
        shown = ", ".join(f"{rung or '?'} {action}" for rung, action in keys[:12])
        print(
            f"\n  FLOOR: {len(keys)} (rung, action) pair(s) measured differing against an "
            f"identical build,\n  and silenced ONLY at the rung they were measured at: {shown}"
            + (f", and {len(keys) - 12} more" if len(keys) > 12 else "")
        )

    build_failed = print_build_differences(found, min_reps)

    if matched == 0 and not differing:
        print(
            "\n  NOTHING WAS COMPARED. Not one action pair yielded a visible-region verdict, so\n"
            "  this run carries no UI verdict at all -- neither a pass nor a failure."
        )
    if build_failed or (differing and not declared_ui_change):
        return Outcome(1, frozenset(compared), _keys(results))
    if differing:
        print(
            "\n  DECLARED UI CHANGE: the PR says it changes the screen (--declared-ui-change), so the "
            "rendering differences above are reported, not failed. Behaviour differences still fail."
        )
    if matched == 0 and not differing:
        return Outcome(2, frozenset(compared), _keys(results))
    return Outcome(0, frozenset(compared), _keys(results))


def compare_all_with(
    paths: list[Path],
    compare,
    key: str,
    select: Optional[set] = None,
    require_complete: bool = False,
) -> tuple[list[tuple], dict]:
    got = collect(paths, select, require_complete = require_complete)
    results = []
    for (shard, rung, rep, sid, action), sides in sorted(got["pairs"].items()):
        cell = f"{rung} {rep}"
        if "base" not in sides or "treatment" not in sides:
            results.append(
                (
                    action,
                    shard,
                    cell,
                    {
                        "verdict": P.NOT_COMPARABLE,
                        "moved": [],
                        "_ran": True,
                        "reason": f"only the {next(iter(sides))} arm recorded this action",
                    },
                )
            )
            continue
        why = _refused(sides)
        if why:
            results.append(
                (
                    action,
                    shard,
                    cell,
                    {"verdict": P.NOT_COMPARABLE, "moved": [], "_ran": True, "reason": why},
                )
            )
            continue
        ran = bool(sides["base"].get("ran")) and bool(sides["treatment"].get("ran"))
        out = compare(sides["base"].get(key), sides["treatment"].get(key))
        out["_ran"] = ran
        idle = P.execution_verdict(sides["base"], sides["treatment"])
        out["one_sided"] = (idle or {}).get("one_sided") or ""
        out["idle_reason"] = (idle or {}).get("idle_reason") or ""
        out["idle_detail"] = (idle or {}).get("reason") or ""
        out["expect_regressed"], out["expect_reason"] = P.expect_regression(
            sides["base"], sides["treatment"]
        )
        results.append((action, shard, cell, out))
    return results, got


def compare_all(
    paths: list[Path],
    select: Optional[set] = None,
    require_complete: bool = False,
) -> tuple[list[tuple], dict]:
    got = collect(paths, select, require_complete = require_complete)
    results = []
    for (shard, rung, rep, sid, action), sides in sorted(got["pairs"].items()):
        cell = f"{rung} {rep}"
        if "base" not in sides or "treatment" not in sides:
            results.append(
                (
                    action,
                    shard,
                    cell,
                    {
                        "verdict": P.NOT_COMPARABLE,
                        "moved": [],
                        "reason": f"only the {next(iter(sides))} arm recorded this action"
                        + (f" in session {sid}" if sid else ""),
                        "style_verdict": P.NOT_COMPARABLE,
                        "style_reason": "",
                    },
                )
            )
            continue
        why = _refused(sides)
        if why:
            results.append(
                (
                    action,
                    shard,
                    cell,
                    {
                        "verdict": P.NOT_COMPARABLE,
                        "moved": [],
                        "reason": why,
                        "style_verdict": P.NOT_COMPARABLE,
                        "style_reason": "",
                    },
                )
            )
            continue
        out = P.compare_rows(sides["base"], sides["treatment"])
        out["outcomes"] = (
            rendering_of(sides["base"].get("parity")),
            rendering_of(sides["treatment"].get("parity")),
        )
        results.append((action, shard, cell, out))
    return results, got


def rung_of_cell(cell: str) -> str:
    return cell.split(" ", 1)[0]


def is_unstable(unstable: frozenset, action: str, cell: str) -> bool:
    return action in unstable or (rung_of_cell(cell), action) in unstable


def unstable_label(entry) -> str:
    return entry if isinstance(entry, str) else f"{entry[1]}@{entry[0]}"


def compared_actions(paths: list[Path]) -> set[str]:
    results, _ = compare_all(paths)
    return {a for a, _s, _c, r in results if r["verdict"] in (P.MATCH, P.DIFFER)}


def actions_needing_an_excuse(paths: list[Path], min_reps: int) -> set[tuple[str, str]]:
    results, _ = compare_all(paths)
    swapped = swapped_between_arms(results, min_reps)
    differing = [
        e for i, e in enumerate(results) if e[3]["verdict"] == P.DIFFER and i not in swapped
    ]
    one_sided = [
        (e[0], e[1], e[2], e[3], e[3].get("one_sided") or None)
        for e in results
        if e[3]["verdict"] == P.NOT_EXERCISED
        and e[3].get("one_sided")
        and not P.racy_execution(e[0], e[3].get("idle_reason") or "")
    ]
    firm_differing, _ = corroborated(differing, min_reps)
    firm_one_sided, _ = corroborated(one_sided, min_reps)
    return {(rung_of_cell(e[2]), e[0]) for e in firm_differing + firm_one_sided}


def audit_null(
    paths: list[Path],
    allow_undecided: frozenset = frozenset(),
    scope: set[str] | None = None,
) -> tuple[int, dict]:
    results, _got = compare_all(paths, require_complete = True)
    if not results:
        return 2, {"reason": "no parity data", "decided": [], "undecided": [], "differed": []}

    by_rung: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
    for action, _shard, cell, r in results:
        by_rung[rung_of_cell(cell)].append((action, r))

    decided, undecided, differed, excused, out_of_scope = [], [], [], [], []
    on_settled = []
    for rung, pairs in sorted(by_rung.items()):
        for action, row in sorted(P.derive_unstable(pairs).items()):
            entry = (rung, action)
            if scope is not None and entry not in scope:
                out_of_scope.append(entry)
                continue
            if row["undetermined"]:
                (excused if action in allow_undecided else undecided).append(entry)
                continue
            decided.append(entry)
            if row.get(P.SETTLED_MATCH) and row[P.SETTLED_MATCH] >= row["observations"]:
                on_settled.append(entry)
            if row["unstable"]:
                differed.append(entry)

    # An unmeasured scoped entry is undecided, not decided.
    missing = []
    if scope is not None:
        seen = set(decided) | set(undecided) | set(excused)
        for entry in sorted(scope - seen):
            missing.append(entry)
            (excused if entry[1] in allow_undecided else undecided).append(entry)

    report_ = {
        "decided": decided,
        "undecided": undecided,
        "excused": excused,
        "out_of_scope": out_of_scope,
        "differed": differed,
        "missing": missing,
        "decided_on_settled_thread": on_settled,
    }
    if scope is not None and not scope:
        report_["reason"] = "the result needs no excuse from this null control"
        return 0, report_
    if not decided:
        report_["reason"] = "no (rung, action) reached min_observations"
        return 1, report_
    if undecided:
        report_["reason"] = (
            "scoped actions the null never measured at all"
            if missing and set(missing) >= set(undecided)
            else "undecided actions outside the excused list"
        )
        return 1, report_
    return 0, report_


def print_null_audit(rc: int, report_: dict, allow_undecided: frozenset) -> None:
    label = {0: "DECIDED", 1: "UNDECIDED", 2: "NO DATA"}[rc]
    print(f"\nNULL CONTROL AUDIT: {label}")
    if rc == 2:
        print("  no comparable base/treatment pair was found in this payload at all.")
        print("  A null control that measured nothing cannot excuse anything, and a result")
        print("  scored against it would be scored against the declared list.")
        return
    print(f"  decided (rung, action):     {len(report_['decided'])}")
    print(f"  of which differed:          {len(report_['differed'])}  (the MEASURED unstable set)")
    if report_.get("decided_on_settled_thread"):
        print(
            f"  of which on the settled thread only: "
            f"{len(report_['decided_on_settled_thread'])}  (a reply was still arriving on every "
            "observation, so its subtree was withheld and the rest of the thread agreed)"
        )
    print(f"  undecided:                  {len(report_['undecided'])}")
    if allow_undecided and report_["excused"]:
        print(
            f"  excused as undecided:       {len(report_['excused'])}  "
            f"({', '.join(sorted(allow_undecided))}) -- each one a hole"
        )
    if report_.get("out_of_scope"):
        print(
            f"  not audited, out of scope:  {len(report_['out_of_scope'])}  "
            "(the result's verdict for these does not turn on an excuse)"
        )
    if rc == 0 and report_.get("reason") == "the result needs no excuse from this null control":
        print(
            "\n  The result matched on everything the unstable set could have moved, so it asked"
            "\n  this null control for no excuses and there was nothing for the audit to require."
        )
        return
    if rc == 0 and not report_["differed"]:
        print(
            "\n  Every action this run exercised reached the observation count and NONE of them"
            "\n  differed against itself. The measured unstable set is empty because there was"
            "\n  nothing to measure, which is the best null control obtainable, not a failure."
        )
    if rc == 1:
        if not report_["decided"]:
            print("\n  NOT ONE (rung, action) reached min_observations.")
        else:
            print("\n  These (rung, action) pairs never reached min_observations:")
            _missing = set(report_.get("missing") or ())
            for rung, action in report_["undecided"][:12]:
                tail = "  -- NO ROWS in the null at all" if (rung, action) in _missing else ""
                print(f"    {action}@{rung}{tail}")
        print(
            "\n  `analysis.parity.derive_unstable` needs two comparable observations of a"
            "\n  (rung, action) before it will decide anything about it, so the first thing to"
            "\n  check is --reps: a single repetition gives one observation per (rung, action)"
            "\n  and leaves every one of them undetermined. The unstable set would then come"
            "\n  back empty and the result would be scored against the DECLARED list."
        )


def unstable_set(paths: list[Path] | None) -> tuple[frozenset, dict, dict]:
    if not paths:
        return frozenset(UNSTABLE_ACTIONS), {}, {}
    results, _ = compare_all(paths, require_complete = True)
    by_rung: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
    for action, _shard, cell, r in results:
        by_rung[rung_of_cell(cell)].append((action, r))
    derived: dict[str, dict] = {}
    measured: set[tuple[str, str]] = set()
    for rung, pairs in sorted(by_rung.items()):
        for action, row in P.derive_unstable(pairs).items():
            derived[f"{action}@{rung}"] = row
            if row["unstable"]:
                measured.add((rung, action))
    checks = P.cross_check(
        P.derive_unstable([(a, r) for a, _s, _c, r in results]), UNSTABLE_ACTIONS
    )
    # Union: an unreachable action must not flip from unstable to stable.
    return frozenset(measured) | frozenset(UNSTABLE_ACTIONS), derived, checks


def in_arm_repeatability(paths: list[Path]) -> tuple[set, set]:
    got = collect(paths, require_complete = True)
    side_a: dict[tuple, dict] = collections.defaultdict(dict)
    for (shard, rung, rep, sid, action), sides in got["pairs"].items():
        row = sides.get("base")
        if isinstance(row, dict):
            side_a[(shard, rung, sid, action)][rep] = row
    unstable: set = set()
    stable: set = set()
    for (_shard, rung, _sid, action), by_rep in side_a.items():
        reps = sorted(by_rep)
        if len(reps) < 2:
            continue
        verdicts = [
            P.compare(by_rep[reps[0]].get("parity"), by_rep[r].get("parity"))["verdict"]
            for r in reps[1:]
        ]
        if any(v == P.DIFFER for v in verdicts):
            unstable.add((rung, action))
        elif all(v == P.MATCH for v in verdicts):
            stable.add((rung, action))
    return unstable, stable


def confine_to_runner(
    unstable: frozenset, local_unstable: set, local_stable: set
) -> tuple[frozenset, list]:
    kept, dropped = set(), []
    for entry in unstable:
        if not isinstance(entry, tuple):
            kept.add(entry)
            continue
        if entry in local_stable and entry not in local_unstable:
            dropped.append(entry)
            continue
        kept.add(entry)
    return frozenset(kept), sorted(dropped)


def corroborated(entries: list[tuple], min_reps: int) -> tuple[list[tuple], list[tuple]]:
    by_action: dict[tuple, list[tuple]] = collections.defaultdict(list)
    for entry in entries:
        direction = entry[4] if len(entry) > 4 else None
        by_action[(entry[0], rung_of_cell(entry[2]), direction)].append(entry)
    firm, weak = [], []
    for group in by_action.values():
        reps = {e[2] for e in group}
        (firm if len(reps) >= min_reps else weak).extend(group)
    return firm, weak


RENDERING_FIELDS: tuple[str, ...] = (
    "root_kind",
    "digest",
    "chars",
    "digest_scaffold",
    "chars_scaffold",
    "messages",
    "overlays",
    "styles",
    "mounted_messages",
    "thread_total",
    "in_flight",
    "streaming",
    "in_flight_unplaced",
    "queued_idle",
    "composer_control",
)


def rendering_of(capture: Optional[dict]) -> Optional[str]:
    if not isinstance(capture, dict) or not capture.get("digest"):
        return None
    fields = {k: capture.get(k) for k in RENDERING_FIELDS}
    return json.dumps(fields, sort_keys = True, default = str)


def swapped_between_arms(results: list[tuple], min_reps: int) -> frozenset[int]:
    if min_reps <= 1:
        return frozenset()
    groups: dict[tuple[str, str], list[tuple[int, str, str, str]]] = collections.defaultdict(list)
    for i, (action, _shard, cell, r) in enumerate(results):
        if r.get("verdict") != P.DIFFER:
            continue
        base, treat = r.get("outcomes") or (None, None)
        if base is None or treat is None or base == treat:
            continue
        groups[(action, rung_of_cell(cell))].append((i, cell, base, treat))
    out: set[int] = set()
    for group in groups.values():
        by_cell: dict[str, dict[tuple[str, str], list[int]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        for i, cell, base, treat in group:
            by_cell[cell][(base, treat)].append(i)
        seen: dict[str, tuple[str, str]] = {}
        for cell, directions in by_cell.items():
            if len(directions) == 1:
                seen[cell] = next(iter(directions))
        used: set[str] = set()
        for cell in sorted(seen):
            if cell in used:
                continue
            base, treat = seen[cell]
            for other in sorted(seen):
                if other not in used and other != cell and seen[other] == (treat, base):
                    used.update((cell, other))
                    break
        for cell in used:
            for rows in by_cell[cell].values():
                out.update(rows)
    return frozenset(out)


def report(
    paths: list[Path],
    label: str,
    unstable: frozenset,
    select: Optional[set] = None,
    min_reps: int = 1,
    min_compared: int = 0,
    declared_ui_change: bool = False,
) -> Outcome:
    results, got = compare_all(paths, select)
    if not results:
        print(
            f"\n{label}: NO PARITY DATA in {len(paths)} payload(s). "
            f"{got['missing']} action rows carried no digest. "
            f"Was this run recorded before the parity instrument existed?"
        )
        return Outcome(2)

    stable_bad, unstable_bad, blind, style_bad, idle = [], [], [], [], []
    inapplicable: list[tuple] = []
    one_sided, one_sided_unstable = [], []
    expect_bad = []
    compared: set[tuple[str, str, str]] = set()
    matched = 0
    swapped = swapped_between_arms(results, min_reps)
    swapped_bad: list[tuple] = []
    for i, (action, shard, cell, r) in enumerate(results):
        if r.get("expect_regressed"):
            expect_bad.append(
                (action, shard, cell, [r.get("expect_reason", "")], r["expect_regressed"])
            )
        if r["verdict"] == P.NOT_APPLICABLE:
            # Stay below the assertion collection: this branch `continue`s.
            inapplicable.append((action, shard, cell, [r.get("reason", "")]))
            continue
        if r["verdict"] == P.NOT_EXERCISED:
            entry = (action, shard, cell, [r.get("reason", "")], r.get("one_sided") or None)
            if r.get("one_sided"):
                _racy = P.racy_execution(action, r.get("idle_reason") or "")
                (one_sided_unstable if _racy else one_sided).append(entry)
            else:
                idle.append(entry)
            continue
        # Collected before the structural refusal: the style probe is independent.
        if r.get("style_verdict") == P.DIFFER:
            style_bad.append((action, shard, cell, [r.get("style_reason", "")]))
        if r["verdict"] == P.NOT_COMPARABLE:
            blind.append((action, shard, cell, [r.get("reason", "")]))
            continue
        if r["verdict"] == P.MATCH:
            matched += 1
            compared.add((action, shard, cell))
            continue
        entry = (action, shard, cell, r["moved"])
        compared.add((action, shard, cell))
        if is_unstable(unstable, action, cell):
            unstable_bad.append(entry)
        elif i in swapped:
            swapped_bad.append(entry)
        else:
            stable_bad.append(entry)

    stable_bad, uncorroborated = corroborated(stable_bad, min_reps)
    one_sided, one_sided_weak = corroborated(one_sided, min_reps)
    expect_bad, expect_weak = corroborated(expect_bad, min_reps)

    print(f"\n{label}  (STRUCTURAL MODE)")
    print(f"  CLAIM: {P.CLAIM_STRUCTURAL}.")
    print(f"  POLICY: {P.POLICY_BY_MODE['structural']}.")
    print(
        "  Under the current policy an OFF-SCREEN-ONLY difference is exempt, and this mode cannot\n"
        "  tell an off-screen difference from an on-screen one. Use --mode visible for a payload\n"
        "  that defers off-screen work deliberately."
    )
    print(f"  {len(results)} action pairs across {len(paths)} shard(s)")
    if got.get("incomplete"):
        print(
            f"  dropped:                    {got['incomplete']} action row(s) whose cell never "
            f"completed (not observations)"
        )
    if got.get("shards_without_cell_rows"):
        print(
            f"  NOT GUARDED:                {got['shards_without_cell_rows']} shard(s) carry no "
            f"cell rows, so completion could not be checked"
        )
    print(f"  matched:                    {matched}")
    latch_normalised = sum(
        1 for _a, _s, _c, r in results if r.get("verdict") == P.MATCH and r.get("fence_latch")
    )
    if latch_normalised:
        print(
            f"    of which fence-latch only: {latch_normalised}  (the only difference was which code "
            f"fences each arm had scrolled past; those fences were compared on their text)"
        )
    print(
        f"  stable actions differing:   {len(stable_bad)}"
        + (f"  (in >= {min_reps} repetitions)" if min_reps > 1 else "")
    )
    if min_reps > 1:
        print(
            f"  uncorroborated:             {len(uncorroborated)}  (a stable action that differed "
            f"in fewer than {min_reps} repetitions; reported, not counted)"
        )
    if swapped_bad:
        print(
            f"  swapped between arms:       {len(swapped_bad)}  (a stable action whose repetitions "
            f"held the same two renderings on opposite arms; reported, not counted)"
        )
    print(
        f"  ran on ONE arm only:        {len(one_sided)}"
        + (f"  (in >= {min_reps} repetitions)" if min_reps > 1 else "")
    )
    print(
        f"  ASSERTION failed on one arm:  {len(expect_bad)}"
        + (f"  (in >= {min_reps} repetitions)" if min_reps > 1 else "")
    )
    print(f"  unstable actions differing: {len(unstable_bad)}  (expected to vary; not a verdict)")
    print(f"  NOT COMPARABLE:             {len(blind)}  (never measured; not a pass)")
    print(f"  NOT EXERCISED:              {len(idle)}  (the action did not run; not coverage)")
    if inapplicable:
        print(
            f"  NOT APPLICABLE:             {len(inapplicable)}  (a windowed mount; the digest "
            f"cannot answer this)"
        )
        print(f"    {inapplicable[0][3][0]}")
        print("    Re-run with --mode behaviour to score these on behavioural invariants.")
    print(
        f"  style probe differing:      {len(style_bad)}  (advisory: display/visibility/"
        f"pointer-events)"
    )

    scored = matched + len(stable_bad) + len(uncorroborated) + len(swapped_bad) + len(unstable_bad)
    assert len(compared) == scored, (len(compared), scored)
    shortfall = coverage_shortfall(scored, len(results), min_compared)
    if shortfall:
        print(f"\n  {shortfall}")
        return Outcome(3, frozenset(compared), _keys(results))

    if expect_bad:
        print(
            "\n  THE ACTION'S OWN ASSERTION FAILED ON ONE ARM -- it ran on both and did its job"
            "\n  on only one, in every repetition. Not excused by the unstable set: that set is a"
            "\n  measurement of whether a DIGEST races, and this is not a digest:"
        )
        for action, shard, cell, why, *_dir in expect_bad:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    if expect_weak:
        print(
            f"\n  UNCORROBORATED assertion failure -- on one arm in fewer than {min_reps} "
            f"repetitions; reported, not counted:"
        )
        for action, shard, cell, why, *_dir in expect_weak[:8]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    if one_sided:
        print(
            "\n  RAN ON ONE ARM ONLY -- one build could perform these and the other could not,"
            "\n  in every repetition. That is a difference between the builds, not lost coverage:"
        )
        for action, shard, cell, why, *_dir in one_sided:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    if one_sided_weak:
        print(
            f"\n  UNCORROBORATED one-arm-only -- ran on one arm in fewer than {min_reps} "
            f"repetitions; reported, not counted:"
        )
        for action, shard, cell, why, *_dir in one_sided_weak[:8]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    if one_sided_unstable:
        print(
            "\n  (reported, not counted) one-arm-only on an action expected to vary between runs"
            "\n  of any build, so which arm reached its slot is a race rather than a signal:"
        )
        for action, shard, cell, why, *_dir in one_sided_unstable[:8]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    decided = matched + len(uncorroborated) + len(swapped_bad) + len(one_sided_weak)
    if stable_bad:
        print("\n  UI PARITY DIFFERENCES ON STABLE ACTIONS -- these need explaining:")
        for action, shard, cell, moved in stable_bad:
            print(f"    {action:<26} {shard} {cell}: {', '.join(moved[:4])}")
    elif decided == 0:
        print(
            f"\n  NOTHING WAS COMPARED. Not one of the {len(results)} pair(s) here yielded a "
            f"structural verdict ({len(inapplicable)} windowed, {len(blind)} not comparable, "
            f"{len(idle)} never exercised, {len(unstable_bad)} differing on actions that differ "
            "against themselves). This is not a pass."
        )
        if inapplicable:
            print("  Re-run with --mode behaviour to score the windowed pairs on invariants.")
    else:
        print(
            "\n  No stable action rendered a different THREAD STRUCTURE between the two arms.\n"
            "  Read that literally. This digest walks the thread and nothing else: it is\n"
            "  sidebar-blind and layout-blind by construction, and it never reads geometry or\n"
            "  CSS custom properties. A change confined to the sidebar, or one that moves things\n"
            "  without restructuring the thread, passes here while being invisible to it.\n"
            "  This is not a statement that the UI is unchanged."
        )

    if uncorroborated:
        print(
            f"\n  UNCORROBORATED -- differed in only one repetition, so not counted as a "
            f"regression:"
        )
        for action, shard, cell, moved in uncorroborated[:8]:
            print(f"    {action:<26} {shard} {cell}: {', '.join(moved[:3])}")

    if swapped_bad:
        print(
            "\n  UNCORROBORATED -- the repetitions SWAPPED the same two renderings between the"
            "\n  arms, so each build produced both and the difference is not a property of either:"
        )
        for action, shard, cell, moved in swapped_bad[:8]:
            print(f"    {action:<26} {shard} {cell}: {', '.join(moved[:3])}")

    if blind:
        print("\n  NOT COMPARABLE -- these surfaces carry no verdict in either direction:")
        for action, shard, cell, why in blind[:8]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    if idle:
        names = sorted({entry[0] for entry in idle})
        print(
            f"\n  NOT EXERCISED -- {len(idle)} pair(s) over {len(names)} action(s) that did not "
            f"run. These surfaces are UNCHECKED, not unchanged:"
        )
        for name in names:
            why = next(entry[3][0] for entry in idle if entry[0] == name)
            print(f"    {name:<26} {why}")

    if style_bad:
        print("\n  (advisory) the bounded computed-style probe differed:")
        for action, shard, cell, why in style_bad[:8]:
            print(f"    {action:<26} {shard} {cell}: {why[0]}")

    if unstable_bad:
        print("\n  (reported, not counted) actions that vary between runs of any build:")
        for action, shard, cell, moved in unstable_bad[:8]:
            print(f"    {action:<26} {shard} {cell}: {', '.join(moved[:3])}")
    if one_sided or expect_bad or (stable_bad and not declared_ui_change):
        return Outcome(1, frozenset(compared), _keys(results))
    if stable_bad:
        print(
            "\n  DECLARED UI CHANGE: the PR says it changes the screen (--declared-ui-change), so the "
            "rendering differences above are reported, not failed. Behaviour differences still fail."
        )

    if decided == 0 and not stable_bad:
        return Outcome(2, frozenset(compared), _keys(results))
    return Outcome(0, frozenset(compared), _keys(results))


def tier_of(paths: list[Path]) -> set[str]:
    tiers: set[str] = set()
    for path in paths:
        for r in rows(path):
            if r.get("row_type") == "run_meta" and r.get("tier"):
                tiers.add(r["tier"])
    return tiers


def one_tier(paths: list[Path], label: str) -> set[str]:
    tiers = tier_of(paths)
    if len(tiers) > 1:
        raise SystemExit(
            f"refusing to score a {label} recorded at more than one tier: {sorted(tiers)}. "
            f"Which actions are unstable is a property of the film, and the fast and standard "
            f"films share the 100K rung, so their pairs would be pooled into one rung's "
            f"observation count. Record each tier into its own --out."
        )
    return tiers


def corpus_of(paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for path in paths:
        for r in rows(path):
            if r.get("row_type") == "run_meta" and r.get("corpus_hash"):
                out.add(r["corpus_hash"])
    return out


def one_corpus(paths: list[Path], label: str) -> set[str]:
    corpora = corpus_of(paths)
    if len(corpora) > 1:
        raise SystemExit(
            f"refusing to score a {label} recorded against more than one corpus: "
            f"{sorted(corpora)}. Which actions are unstable is a property of the thread the film "
            f"drove, and `derive_unstable` pools observations without asking which corpus they "
            f"came from, so two one-repetition runs would satisfy min_observations together and "
            f"report DECIDED from two different films. Record each corpus into its own --out."
        )
    return corpora


def cross_side_mismatch(
    tiers: set[str], null_tiers: set[str], corpora: set[str], null_corpora: set[str]
) -> str:
    for axis, mine, theirs in (
        ("tier", tiers, null_tiers),
        ("corpus", corpora, null_corpora),
    ):
        if mine and theirs and mine != theirs:
            return (
                f"the null control was recorded at {axis} {sorted(theirs)} and this payload at "
                f"{sorted(mine)}. Which actions are unstable depends on the film's slot spacing "
                f"and on the thread the film drove, so this unstable set does not transfer. "
                f"Re-record the null control alongside the payload."
            )
    return ""


def shards_of(pattern: str) -> list[Path]:
    path = Path(pattern)
    root, stem = path.parent, path.name
    return sorted(p / "payload.jsonl" for p in root.glob(stem) if (p / "payload.jsonl").exists())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("payloads", nargs = "+", help = "studiobench output dirs (globs allowed)")
    ap.add_argument(
        "--null",
        metavar = "OUTDIR",
        action = "append",
        default = [],
        help = "a base-vs-base run to derive the unstable set from",
    )
    ap.add_argument(
        "--mode",
        choices = ("auto", "digest", "structural", "visible", "behaviour", "behavior"),
        default = "auto",
        help = (
            "auto (default) decides per ACTION PAIR from the payload: a fully mounted pair is "
            "scored structurally, a windowed pair is scored on the VISIBLE REGION and then on "
            "behavioural invariants, and one payload can contain both; digest forces the "
            "thread-structure comparison on every pair; visible forces the visible-region one; "
            "behaviour forces the behavioural one. `structural` is an alias for `digest` and `behavior` for `behaviour`"
        ),
    )
    ap.add_argument(
        "--min-reps",
        type = int,
        default = 1,
        dest = "min_reps",
        help = "how many DISTINCT repetitions of an action must show the same stable difference "
        "before it counts as a regression. 1 is the historical behaviour. 2 refuses to call a "
        "difference seen in one repetition of two a change to the build, which is what every "
        "measured false alarm has been",
    )
    ap.add_argument(
        "--min-compared",
        type = int,
        default = 0,
        dest = "min_compared",
        help = "fail unless at least this many action pairs carry a real verdict. Defends "
        "COVERAGE, which is what a missed slot actually costs a job that reads no timings, "
        "rather than punctuality, which costs it nothing",
    )
    ap.add_argument(
        "--audit-null",
        action = "store_true",
        dest = "audit_null",
        help = "treat the positional payload as a base-vs-base run and exit non-zero unless it "
        "DECIDED every action it exercised. Asks whether the null control was capable of an "
        "opinion, not whether it happened to find one: a null in which nothing differed is the "
        "best one obtainable and must pass",
    )
    ap.add_argument(
        "--compared-in",
        metavar = "OUTDIR",
        action = "append",
        default = [],
        dest = "compared_in",
        help = "with --audit-null: the RESULT run, so the audit only requires the null to have "
        "decided the actions whose verdict the unstable set actually changes -- the corroborated "
        "differences and the corroborated one-arm-only actions. An action nothing was going to "
        "excuse needs no excuse. Uses --min-reps, so pass the verdict's own value",
    )
    ap.add_argument(
        "--declared-ui-change",
        action = "store_true",
        help = "the PR declares that it changes the screen: rendering differences are reported, not "
        "failed. One-arm-only actions, failed action assertions and behaviour differences still fail",
    )
    ap.add_argument(
        "--allow-undecided",
        metavar = "ACTIONS",
        dest = "allow_undecided",
        default = "",
        help = "comma-separated action names --audit-null may leave undecided. Only for an "
        "action the fixture genuinely cannot perform, and say which: every name here is a hole",
    )
    args = ap.parse_args(argv)
    args.mode = {"structural": "digest", "behavior": "behaviour"}.get(args.mode, args.mode)

    plan: list[dict] = []
    for pattern in args.payloads:
        paths = shards_of(pattern)
        if not paths:
            plan.append({"pattern": pattern, "paths": [], "windowed": set(), "structural": None})
            continue
        if args.mode == "digest":
            plan.append({"pattern": pattern, "paths": paths, "windowed": set(), "structural": None})
            continue
        if args.mode in ("visible", "behaviour"):
            plan.append(
                {
                    "pattern": pattern,
                    "paths": paths,
                    "windowed": set(collect(paths)["pairs"]),
                    "structural": set(),
                    "why": f"forced by --mode {args.mode}",
                    "forced": True,
                }
            )
            continue
        decided = decide_modes(paths)
        windowed = {key for key, (mode, _why) in decided.items() if mode == WINDOWED}
        plan.append(
            {
                "pattern": pattern,
                "paths": paths,
                "windowed": windowed,
                # None, not empty, so `report` reaches NO PARITY DATA.
                "structural": (set(decided) - windowed) if decided else None,
                "why": next((w for _k, (m, w) in sorted(decided.items()) if m == WINDOWED), ""),
            }
        )

    worst = 0
    scored_windowed = 0
    compared_pairs: dict[str, set[tuple]] = {}
    seen_pairs: dict[str, set[tuple]] = {}

    def note(pattern: str, out: "Outcome") -> None:
        compared_pairs.setdefault(pattern, set()).update(out.compared)
        seen_pairs.setdefault(pattern, set()).update(out.seen)

    vis_unstable: Optional[frozenset[tuple[str, str]]] = None
    vis_null_tiers: set[str] = set()
    vis_null_corpora: set[str] = set()
    for entry in plan:
        win, struct = entry["windowed"], entry["structural"] or set()
        if not win and not entry.get("forced"):
            continue
        pattern, paths = entry["pattern"], entry["paths"]
        print(f"\nWINDOWED PAIRS in {pattern}: {entry.get('why') or 'none measured or declared'}")
        if entry.get("forced"):
            print(
                f"  FORCED: all {len(win)} pair(s) are scored by --mode {args.mode}, whatever the "
                "payload says about itself."
            )
        else:
            print(
                f"  MODE DECIDED PER ACTION PAIR: {len(win)} of {len(win) + len(struct)} pair(s) "
                f"are scored on the visible region and on behavioural invariants here; "
                f"{len(struct)} fully mounted pair(s) are scored structurally further down."
            )
        for key in sorted(win)[:8]:
            print(f"    windowed:   {key[0]} {key[1]} {key[2]} {key[4]}")
        if len(win) > 8:
            print(f"    ... and {len(win) - 8} more windowed pair(s)")
        scored_windowed += len(win)
        windowed_compared: Optional[frozenset[tuple]] = None
        windowed_seen: set[tuple] = set()
        if args.mode in ("auto", "visible"):
            if vis_unstable is None:
                vis_null: list[Path] = []
                for pat in args.null:
                    vis_null.extend(shards_of(pat))
                vis_unstable = visible_unstable_set(vis_null)
                vis_null_tiers = one_tier(vis_null, "null control")
                vis_null_corpora = one_corpus(vis_null, "null control")
            floor = vis_unstable
            mismatch = cross_side_mismatch(
                one_tier(paths, "payload"),
                vis_null_tiers,
                one_corpus(paths, "payload"),
                vis_null_corpora,
            )
            if floor and mismatch:
                print(
                    f"\n  FLOOR REFUSED: {mismatch} It is NOT applied, and the visible differences "
                    f"below are unfloored: record a null control alongside this payload before "
                    f"reading them as findings."
                )
                floor = frozenset()
            vis = visible_report(
                paths,
                f"UI PARITY: {pattern}",
                floor,
                select = win,
                min_reps = args.min_reps,
                declared_ui_change = args.declared_ui_change,
            )
            worst = max(worst, int(vis))
            windowed_compared = frozenset(vis.compared)
            windowed_seen |= set(vis.seen)
        if args.mode in ("auto", "behaviour"):
            beh = behaviour_report(
                paths,
                f"UI PARITY: {pattern}",
                windowed = args.mode == "auto" or any_windowed(paths) is not None,
                select = win,
                min_reps = args.min_reps,
            )
            worst = max(worst, int(beh))
            if windowed_compared is None:
                windowed_compared = frozenset(beh.compared)
            windowed_seen |= set(beh.seen)
        if windowed_compared is not None:
            compared_pairs.setdefault(pattern, set()).update(windowed_compared)
            seen_pairs.setdefault(pattern, set()).update(windowed_seen)

    # Audit before the structural early return, which windowed modes take.
    if args.audit_null:
        allow = frozenset(a.strip() for a in args.allow_undecided.split(",") if a.strip())
        scope = None
        if args.compared_in:
            scope_paths: list[Path] = []
            for pattern in args.compared_in:
                scope_paths.extend(shards_of(pattern))
            if not scope_paths:
                print(f"--compared-in matched no payload: {args.compared_in}")
                return 2
            scope = actions_needing_an_excuse(scope_paths, args.min_reps)
            named = ", ".join(f"{action}@{rung}" for rung, action in sorted(scope))
            print(
                f"auditing against the {len(scope)} (rung, action) pair(s) whose verdict the "
                f"unstable set decides, of the {len(compared_actions(scope_paths))} action(s) "
                f"the result compared: {named or '(none -- nothing needs an excuse)'}"
            )
        worst = 0
        for pattern in args.payloads:
            paths = shards_of(pattern)
            if not paths:
                print(f"\nno payload found for {pattern}")
                worst = max(worst, 2)
                continue
            one_tier(paths, "null control")
            one_corpus(paths, "null control")
            rc, report_ = audit_null(paths, allow, scope)
            print(f"\nauditing {pattern} as a null control")
            print_null_audit(rc, report_, allow)
            worst = max(worst, rc)
        return worst

    remaining = [e for e in plan if e["structural"] is None or e["structural"]]
    if not remaining:
        return _floored(worst, compared_pairs, seen_pairs, args.min_compared)
    if scored_windowed:
        print(
            f"\n  {len(remaining)} payload(s) still hold fully mounted pairs, which are scored "
            "structurally below and not behaviourally."
        )

    null_paths: list[Path] = []
    for pattern in args.null:
        null_paths.extend(shards_of(pattern))
    null_tiers = one_tier(null_paths, "null control")
    null_corpora = one_corpus(null_paths, "null control")
    unstable, derived, checks = unstable_set(null_paths or None)
    if derived:
        print(f"UNSTABLE SET DERIVED from {len(null_paths)} null-control shard(s)")
        for key, entries in checks.items():
            print(f"  {key:<32} {', '.join(entries) if entries else '(none)'}")
        print(
            f"  scoring against {len(unstable)} unstable entr(ies), `action@rung` where the "
            f"instability was MEASURED at one rung: "
            f"{', '.join(sorted(unstable_label(e) for e in unstable))}"
        )
    else:
        print(
            f"UNSTABLE SET DECLARED, not measured: "
            f"{', '.join(sorted(unstable_label(e) for e in unstable))}"
        )
        print("  pass --null OUTDIR of a base-vs-base run to derive it instead.")

    scored_structural = 0
    for entry in remaining:
        pattern, paths, select = entry["pattern"], entry["paths"], entry["structural"]
        if not paths:
            print(f"\nno payload found for {pattern}")
            worst = max(worst, 2)
            continue
        tiers = one_tier(paths, "payload")
        corpora = one_corpus(paths, "payload")
        mismatch = cross_side_mismatch(tiers, null_tiers, corpora, null_corpora)
        if mismatch:
            print(f"\n  REFUSING to score {pattern}: {mismatch}")
            worst = max(worst, 2)
            continue
        effective = unstable
        if derived:
            local_unstable, local_stable = in_arm_repeatability(paths)
            effective, dropped = confine_to_runner(unstable, local_unstable, local_stable)
            if dropped:
                print(
                    f"\n  {len(dropped)} imported exemption(s) DROPPED: this runner ran "
                    f"{'them' if len(dropped) > 1 else 'it'} twice against one build and got the "
                    f"same DOM, so the null's race did not reproduce here: "
                    f"{', '.join(unstable_label(e) for e in dropped)}"
                )
        label = f"UI PARITY: {pattern}"
        if select is not None and entry["windowed"]:
            label += (
                f"  ({len(select)} fully mounted pair(s) of "
                f"{len(select) + len(entry['windowed'])})"
            )
        scored_structural += len(select) if select is not None else 0
        # No `min_compared` here: a per-report floor would split the coverage count.
        struct = report(
            paths,
            label,
            effective,
            select,
            args.min_reps,
            declared_ui_change = args.declared_ui_change,
        )
        worst = max(worst, int(struct))
        note(pattern, struct)
    if scored_windowed and scored_structural:
        print(
            f"\nCOMBINED EXIT STATUS {worst}: {scored_windowed} pair(s) scored on the visible "
            f"region and behavioural invariants, {scored_structural} scored structurally. Any "
            "mode's failure fails the run."
        )
    return _floored(worst, compared_pairs, seen_pairs, args.min_compared)


if __name__ == "__main__":
    raise SystemExit(main())
