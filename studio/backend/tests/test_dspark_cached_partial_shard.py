"""Offline DSpark reuse must not pick shard 1 of a split download whose siblings are missing."""

from pathlib import Path

from core.inference.llama_cpp import LlamaCppBackend


def _backend(monkeypatch, snapshots: list[Path]) -> LlamaCppBackend:
    monkeypatch.setattr(
        "utils.models.model_config._iter_hf_cache_snapshots", lambda *a, **k: snapshots
    )
    return LlamaCppBackend.__new__(LlamaCppBackend)


def test_partial_q8_split_falls_back_to_complete_bf16(tmp_path, monkeypatch):
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    head = first / "dspark-model-Q8_0-00001-of-00002.gguf"
    # The second shard lives in another snapshot: llama-server only opens siblings next to shard 1.
    tail = second / "dspark-model-Q8_0-00002-of-00002.gguf"
    fallback = second / "dspark-model-BF16.gguf"
    for part in (head, tail, fallback):
        part.write_bytes(b"x")
    backend = _backend(monkeypatch, [first, second])

    assert backend._cached_repo_dspark_drafter("org/repo") == str(fallback)


def test_complete_q8_split_is_still_preferred(tmp_path, monkeypatch):
    snap = tmp_path / "snap"
    snap.mkdir()
    head = snap / "dspark-model-Q8_0-00001-of-00002.gguf"
    for part in (
        head,
        snap / "dspark-model-Q8_0-00002-of-00002.gguf",
        snap / "dspark-model-BF16.gguf",
    ):
        part.write_bytes(b"x")
    backend = _backend(monkeypatch, [snap])

    assert backend._cached_repo_dspark_drafter("org/repo") == str(head)


def test_only_partial_split_cached_returns_none(tmp_path, monkeypatch):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "dspark-model-Q8_0-00001-of-00003.gguf").write_bytes(b"x")
    (snap / "dspark-model-Q8_0-00003-of-00003.gguf").write_bytes(b"x")
    backend = _backend(monkeypatch, [snap])

    assert backend._cached_repo_dspark_drafter("org/repo") is None


def test_unsplit_q8_preferred_over_bf16(tmp_path, monkeypatch):
    snap = tmp_path / "snap"
    snap.mkdir()
    q8 = snap / "dspark-model-Q8_0.gguf"
    for part in (q8, snap / "dspark-model-BF16.gguf"):
        part.write_bytes(b"x")
    backend = _backend(monkeypatch, [snap])

    assert backend._cached_repo_dspark_drafter("org/repo") == str(q8)
