# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exhaustive schedules use the production decisions, with transfers as explicit fake steps."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .test_hf_download_pinned_revision import _BACKEND, _FakeHub, _NEW, _OLD, _REPO


_RACE_CHILD = r"""
import hashlib, os, sys, threading
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from huggingface_hub import snapshot_download, hf_hub_download
from hub.workers import hf_download as w
from hub.utils.download_manifest import ExpectedFile
repo_id, old, new = 'fake/repo', 'a' * 40, 'b' * 40
cache = Path(os.environ['HF_HUB_CACHE'])
weights = 'model.safetensors'
kwargs = dict(repo_id=repo_id, token=False, allow_patterns=[weights])
old_path = Path(snapshot_download(revision=old, **kwargs))
ref = old_path.parent.parent / 'refs' / 'main'
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(old)
old_ready, new_ready, old_done = (threading.Event() for _ in range(3))
results, errors = {}, []
def old_transfer(**kw):
    old_ready.set()
    assert new_ready.wait(10)
    return snapshot_download(**kw)
def new_transfer(**kw):
    new_ready.set()
    assert old_done.wait(10)
    return snapshot_download(**kw)
def run(name, transfer, commit, size):
    try:
        results[name] = w._pinned_snapshot_download(
            transfer, commit, expected_files=[ExpectedFile(weights, size)], **kwargs)
    except BaseException as exc:
        errors.append(repr(exc))
    finally:
        if name == 'old':
            old_done.set()
a = threading.Thread(target=run, args=('old', old_transfer, old, old_path.joinpath(weights).stat().st_size))
b = threading.Thread(target=run, args=('new', new_transfer, new, int(sys.argv[2])))
a.start()
assert old_ready.wait(10)
b.start()
a.join(20)
b.join(20)
assert not a.is_alive() and not b.is_alive()
assert not errors, errors
assert set(results) == {'old', 'new'}, results
assert Path(results['new']).joinpath(weights).is_file()
loaded = hf_hub_download(repo_id, weights, cache_dir=str(cache), local_files_only=True)
assert new in loaded, (ref.read_text(), loaded)
assert hashlib.sha256(Path(loaded).read_bytes()).hexdigest() == sys.argv[3]
print('Both workers succeeded; offline hf_hub_download resolved verified B.')
"""


def test_cached_a_finishes_before_later_b_does_not_disown_b(tmp_path):
    """A's no-op completion must not revoke the later-started B's publication."""
    hub = _FakeHub()
    try:
        weights = hub.commits[_NEW]["model.safetensors"]
        env = dict(os.environ)
        env.pop("HF_TOKEN", None)
        env.update(
            HF_ENDPOINT = hub.endpoint,
            HF_HOME = str(tmp_path / "hf"),
            HF_HUB_CACHE = str(tmp_path / "hf" / "hub"),
            HF_HUB_DISABLE_XET = "1",
            HF_HUB_ENABLE_HF_TRANSFER = "0",
            HF_HUB_DISABLE_TELEMETRY = "1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN = "1",
            HF_HUB_OFFLINE = "0",
            CUDA_VISIBLE_DEVICES = "",
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _RACE_CHILD,
                str(_BACKEND),
                str(len(weights)),
                hashlib.sha256(weights).hexdigest(),
            ],
            env = env,
            text = True,
            capture_output = True,
            timeout = 60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        hub.close()


_COMMITS, _OUTCOMES = (_OLD, _NEW), ("ok", "fail", "cancel", "killed")


@pytest.mark.parametrize("workers,orderings", [(2, 70), (3, 5775)])
@pytest.mark.parametrize("previous", [None, _OLD, _NEW])
def test_every_publication_interleaving(workers, orderings, previous):
    """Every linear extension of start < transfer-done < verify-result < finish, under every commit and
    outcome assignment. Schedules that reach the same reducer state and history facts are walked on as
    one and counted: the reducers are pure functions of a frozen state, so what follows is the same.
    For three workers, canonical starts remove only worker-label symmetry."""
    from hub.workers import hf_download as w

    canonical_starts = workers == 3
    # Per worker: (phase, commit, outcome, sequence). A choice is made at the first step that reads it.
    begin = (((0, None, None, None),) * workers, (), w._MainRefState(published_commit = previous))
    # node -> [schedules leading here, one of them]
    layer = {begin: [1, ()]}
    for _step in range(4 * workers):
        following = {}
        for (states, started, state), (paths, history) in layer.items():
            first_unstarted = next((i for i, s in enumerate(states) if not s[0]), None)
            for worker, (phase, commit, outcome, sequence) in enumerate(states):
                if phase == 4 or (canonical_starts and phase == 0 and worker != first_unstarted):
                    continue
                for choice in {0: _COMMITS, 2: _OUTCOMES}.get(phase, (None,)):
                    after, order = state, started
                    now = (phase + 1, commit, outcome, sequence)
                    where = (*history, (worker, phase, choice))
                    if phase == 0:
                        after, sequence_now = w._start_main_ref(state, choice, str(worker))
                        now, order = (1, choice, None, sequence_now), (*started, worker)
                    elif phase == 1:
                        pass  # fake transfer: no ref side effects
                    elif phase == 2:
                        now = (3, commit, choice, sequence)
                    # Only the final step may change a ref; killed attempts leave via the production
                    # pruning reducer.
                    elif outcome == "killed":
                        after = w._prune_main_ref_attempts(
                            state, lambda owner: owner != str(worker)
                        )
                    else:
                        after = w._finish_main_ref(state, sequence, outcome == "ok")
                    peers = (*states[:worker], now, *states[worker + 1 :])
                    if phase != 3 or outcome != "ok":
                        # failure/cancel cannot hide a peer
                        assert after.published_commit == state.published_commit, where
                    # Oracle: newest verified success among starts, not the reducer's sequence.
                    winner = next(
                        (i for i in reversed(order) if peers[i][0] == 4 and peers[i][2] == "ok"),
                        None,
                    )
                    expected = previous if winner is None else peers[winner][1]
                    assert after.published_commit == expected, where
                    running = [i for i in order if peers[i][0] < 4]
                    assert dict(after.attempts) == {
                        peers[i][3]: peers[i][1] for i in running
                    }, where
                    assert dict(after.owners) == {peers[i][3]: str(i) for i in running}, where
                    seen = following.setdefault((peers, order, after), [0, where])
                    seen[0] += paths
        layer = following
    checked = 0
    for (states, _started, state), (paths, history) in layer.items():
        assert not state.attempts, history
        assert not state.owners, history
        checked += paths
    assert checked == orderings * 8**workers
    print(f"{workers} workers, initial={previous}: {checked:,} schedules checked")


@pytest.mark.parametrize(
    "outcome", ["fail", "cancel", "verify_fail", "verify_cancel", "wrong_commit"]
)
@pytest.mark.parametrize("previous", [None, _OLD])
def test_failed_attempt_never_exposes_landed_partial(monkeypatch, tmp_path, outcome, previous):
    from huggingface_hub import constants
    from hub.workers import hf_download as w
    from hub.utils import download_manifest as dm

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--fake--repo"
    ref = repo / "refs" / "main"
    if previous is not None:
        ref.parent.mkdir(parents = True)
        ref.write_text(previous)
    calls = []

    def transfer(**kwargs):
        calls.append(kwargs["revision"])
        assert w._read_ref(ref) == previous
        target = repo / "snapshots" / (_OLD if outcome == "wrong_commit" else _NEW)
        target.mkdir(parents = True)
        (target / "weights").write_bytes(b"partial")
        if outcome == "fail":
            raise OSError("transfer failed after bytes landed")
        if outcome == "cancel":
            raise KeyboardInterrupt
        return str(target)

    if outcome == "verify_cancel":

        def cancel(*args):
            raise KeyboardInterrupt

        monkeypatch.setattr(dm, "verify_against_disk", cancel)
    with pytest.raises(KeyboardInterrupt if "cancel" in outcome else OSError):
        w._pinned_snapshot_download(
            transfer,
            _NEW,
            repo_id = _REPO,
            expected_files = [dm.ExpectedFile("weights", 100)],
        )
    assert calls == [_NEW]  # failure never retries an older branch snapshot
    assert w._read_ref(ref) == previous
    state_file = tmp_path / ".locks" / repo.name / "studio-main.json"
    state = w._load_main_ref_state(state_file, previous)
    assert not state.attempts
    assert state.published_sequence == 0


def test_coordination_failure_does_not_transfer_unpinned(monkeypatch, tmp_path):
    from huggingface_hub import constants
    from hub.workers import hf_download as w

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    state_file = tmp_path / ".locks" / "models--fake--repo" / "studio-main.json"
    state_file.parent.mkdir(parents = True)
    state_file.write_text("{broken journal")

    def transfer(**kwargs):
        pytest.fail("coordination failure must not run an unpinned transfer")

    with pytest.raises(json.JSONDecodeError):
        w._pinned_snapshot_download(transfer, _NEW, repo_id = _REPO)


def test_temporary_ref_files_stay_outside_refs(monkeypatch, tmp_path):
    from hub.workers import hf_download as w

    ref = tmp_path / "repo" / "refs" / "main"
    replace = os.replace

    def checked_replace(source, target):
        assert Path(source).parent == ref.parent.parent
        assert list(ref.parent.iterdir()) == []
        replace(source, target)

    monkeypatch.setattr(w.os, "replace", checked_replace)
    w._write_ref(ref, _OLD)
    assert list(ref.parent.iterdir()) == [ref]
    assert ref.read_text() == _OLD


@pytest.mark.parametrize("failure", ["state", "ref", "cancel_after_replace"])
def test_failed_publication_does_not_disown_older_success(monkeypatch, tmp_path, failure):
    from huggingface_hub import constants
    from hub.workers import hf_download as w

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--fake--repo"
    ref = repo / "refs" / "main"
    ref.parent.mkdir(parents = True)
    baseline = "c" * 40
    ref.write_text(baseline)
    original_write = w._write_ref
    injected = False

    def write(path, value):
        nonlocal injected
        is_publication = (
            path.name == "studio-main.json" and json.loads(value)["published_sequence"] == 2
            if failure == "state"
            else path == ref and value == _NEW
        )
        if is_publication and not injected:
            injected = True
            if failure == "cancel_after_replace":
                original_write(path, value)
                raise KeyboardInterrupt
            raise OSError("publication write failed")
        original_write(path, value)

    monkeypatch.setattr(w, "_write_ref", write)

    def new_transfer(**kwargs):
        target = repo / "snapshots" / _NEW
        target.mkdir(parents = True)
        return str(target)

    def old_transfer(**kwargs):
        with pytest.raises(KeyboardInterrupt if failure == "cancel_after_replace" else OSError):
            w._pinned_snapshot_download(new_transfer, _NEW, repo_id = _REPO)
        assert injected
        assert ref.read_text() == baseline
        target = repo / "snapshots" / _OLD
        target.mkdir(parents = True)
        return str(target)

    w._pinned_snapshot_download(old_transfer, _OLD, repo_id = _REPO)
    assert ref.read_text() == _OLD
    state_file = tmp_path / ".locks" / repo.name / "studio-main.json"
    state = w._load_main_ref_state(state_file, baseline)
    assert state.published_sequence == 1
    assert not state.attempts
