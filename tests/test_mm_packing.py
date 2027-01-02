# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from unsloth.utils.mm_packing import (  # noqa: E402
    pack_multimodal_documents,
    prepare_packed_multimodal_model,
)


def _text(ids):
    t = torch.tensor([ids])
    return {
        "input_ids": t,
        "attention_mask": torch.ones_like(t),
        "mm_token_type_ids": torch.zeros_like(t),
        "labels": t.clone(),
    }


def _image(ids, n_img, patches):
    d = _text(ids)
    d["mm_token_type_ids"] = (torch.tensor([ids]) == 9).long()
    d["pixel_values"] = torch.full((n_img, patches, 4), float(len(ids)))
    d["image_position_ids"] = torch.ones(n_img, patches, 2, dtype = torch.long)
    return d


def _audio(ids, frames):
    d = _text(ids)
    d["input_features"] = torch.ones(1, frames, 3)
    d["input_features_mask"] = torch.ones(1, frames, dtype = torch.bool)
    return d


def test_layout_positions_lengths_and_boundary_labels():
    docs = [_text([1, 2, 3]), _image([4, 9, 9, 5], 1, 6), _text([6, 7])]
    out = pack_multimodal_documents(docs)
    assert out["input_ids"].tolist() == [[1, 2, 3, 4, 9, 9, 5, 6, 7]]
    assert out["position_ids"].tolist() == [[0, 1, 2, 0, 1, 2, 3, 0, 1]]
    assert out["packed_seq_lengths"].tolist() == [3, 4, 2]
    assert out["packed_seq_lengths"].dtype == torch.int32
    assert out["labels"].tolist() == [[1, 2, 3, -100, 9, 9, 5, -100, 7]]
    assert out["mm_token_type_ids"].tolist() == [[0, 0, 0, 0, 1, 1, 0, 0, 0]]
    assert "attention_mask" not in out
    assert out["pixel_values"].shape == (1, 6, 4)


def test_media_concatenate_in_document_order_and_pad_with_the_model_padding():
    docs = [_image([9, 1], 2, 6), _text([2]), _image([9, 9, 3], 1, 8)]
    out = pack_multimodal_documents(docs)
    pv, pos = out["pixel_values"], out["image_position_ids"]
    assert pv.shape == (3, 8, 4) and pos.shape == (3, 8, 2)
    assert pv[:2, :6].eq(2.0).all() and pv[2].eq(3.0).all()
    assert pv[:2, 6:].eq(0).all()
    assert pos[:2, 6:].eq(-1).all() and pos[:2, :6].eq(1).all()  # (-1, -1) = padding patch


def test_audio_frames_pad_with_a_false_mask():
    out = pack_multimodal_documents([_audio([1, 2], 5), _audio([3], 7)])
    assert out["input_features"].shape == (2, 7, 3)
    assert out["input_features_mask"].tolist() == [[True] * 5 + [False] * 2, [True] * 7]


def test_padding_inside_a_document_is_stripped():
    d = _text([1, 2, 0, 0])
    d["attention_mask"] = torch.tensor([[1, 1, 0, 0]])
    out = pack_multimodal_documents([d, _text([5])])
    assert out["input_ids"].tolist() == [[1, 2, 5]]
    assert out["packed_seq_lengths"].tolist() == [2, 1]


@pytest.mark.parametrize("key", ["pixel_values_videos", "image_grid_thw", "pixel_attention_mask"])
def test_unproven_media_keys_are_refused(key):
    # Grids and video rows need per-document mRoPE positions; without them they are refused too.
    d = _text([1])
    d[key] = torch.ones(1, 2)
    with pytest.raises(ValueError, match = "cannot pack"):
        pack_multimodal_documents([d])


def test_unsupported_models_are_refused():
    llava = SimpleNamespace(config = SimpleNamespace(model_type = "llava"))
    with pytest.raises(ValueError, match = "only supported"):
        prepare_packed_multimodal_model(llava)


class _FakeQwenVL(torch.nn.Module):
    """get_rope_index stand-in: image id 9 gets position 100 + token index."""

    def __init__(self, model_type = "qwen2_5_vl"):
        super().__init__()
        self.config = SimpleNamespace(model_type = model_type, image_token_id = 9, video_token_id = 8)
        self.calls = []

    def get_rope_index(
        self,
        input_ids,
        image_grid_thw = None,
        video_grid_thw = None,
        attention_mask = None,
    ):
        self.calls.append(
            (input_ids.clone(), None if image_grid_thw is None else image_grid_thw.clone())
        )
        pos = torch.arange(input_ids.shape[1]).expand(3, 1, -1).clone()
        pos[:, input_ids == 9] += 100
        return pos, torch.zeros(1, 1)


def _qwen_image(ids, rows, grid):
    d = _text(ids)
    d["pixel_values"] = torch.full((rows, 6), float(len(ids)))
    d["image_grid_thw"] = torch.tensor([grid])
    return d


def test_mrope_documents_get_their_own_planes_and_a_text_plane():
    model = _FakeQwenVL()
    rope_index = prepare_packed_multimodal_model(model)
    docs = [
        _qwen_image([1, 9, 2], 4, [1, 2, 2]),
        _text([3, 4]),
        _qwen_image([9, 9, 5], 8, [1, 2, 4]),
    ]
    out = pack_multimodal_documents(docs, rope_index = rope_index)
    pos = out["position_ids"]
    assert pos.shape == (4, 1, 8)
    assert pos[0, 0].tolist() == [
        0,
        1,
        2,
        0,
        1,
        0,
        1,
        2,
    ]  # text plane: the packed mask / varlen bounds
    assert pos[1, 0].tolist() == [0, 101, 2, 0, 1, 100, 101, 2]  # each document's own mRoPE planes
    assert len(model.calls) == 3 and model.calls[1][1] is None
    assert model.calls[2][1].tolist() == [[1, 2, 4]]
    assert out["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4]]
    assert out["pixel_values"].shape == (12, 6)
    assert out["packed_seq_lengths"].tolist() == [3, 2, 3]


def test_mrope_token_types_are_derived_when_the_processor_gives_none():
    seen = {}

    class NeedsTypes(_FakeQwenVL):
        def get_rope_index(
            self,
            input_ids,
            mm_token_type_ids,
            image_grid_thw = None,
            **kwargs,
        ):
            seen["types"] = mm_token_type_ids.tolist()
            return torch.arange(input_ids.shape[1]).expand(3, 1, -1).clone(), None

    d = _qwen_image([1, 9, 8], 4, [1, 2, 2])
    del d["mm_token_type_ids"]
    pack_multimodal_documents(
        [d], rope_index = prepare_packed_multimodal_model(NeedsTypes("qwen3_vl"))
    )
    assert seen["types"] == [[0, 1, 2]]


def test_mrope_rows_of_different_width_are_refused():
    rope_index = prepare_packed_multimodal_model(_FakeQwenVL())
    a, b = _qwen_image([9], 4, [1, 2, 2]), _qwen_image([9], 4, [1, 2, 2])
    b["pixel_values"] = torch.ones(4, 7)
    with pytest.raises(ValueError, match = "differ in width"):
        pack_multimodal_documents([a, b], rope_index = rope_index)


def test_mrope_model_without_get_rope_index_is_refused():
    with pytest.raises(ValueError, match = "get_rope_index"):
        prepare_packed_multimodal_model(
            SimpleNamespace(config = SimpleNamespace(model_type = "qwen3_vl"))
        )


def test_mrope_kill_switch_restores_the_refusal(monkeypatch):
    import importlib

    import unsloth.utils.mm_packing as mm

    monkeypatch.setenv("UNSLOTH_VLM_MROPE_PACKING", "0")
    try:
        importlib.reload(mm)
        assert "qwen2_5_vl" not in mm.SUPPORTED_PACKED_MULTIMODAL_MODEL_TYPES
        with pytest.raises(ValueError, match = "only supported"):
            mm.prepare_packed_multimodal_model(_FakeQwenVL())
    finally:
        monkeypatch.delenv("UNSLOTH_VLM_MROPE_PACKING")
        importlib.reload(mm)
    assert "qwen2_5_vl" in mm.SUPPORTED_PACKED_MULTIMODAL_MODEL_TYPES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _collator(padding_free = True, **slots):
    from unsloth.trainer import UnslothVisionDataCollator

    collator = object.__new__(UnslothVisionDataCollator)
    collator._padding_free = padding_free
    collator._deferring_check = False
    collator._checked_video_paths = set()
    for name, value in slots.items():
        setattr(collator, name, value)
    return collator


def test_supervision_is_judged_over_the_batch_not_per_document(monkeypatch):
    from unsloth.trainer import UnslothVisionDataCollator, _UnslothVisionDataCollatorBase

    if not hasattr(_UnslothVisionDataCollatorBase, "_check_supervised"):
        pytest.skip("this unsloth_zoo has no supervision check")
    empty, trained = _text([1, 2, 3]), _text([4, 5])
    empty["labels"][:] = -100
    docs = iter([empty, trained])
    seen = []

    def collate(self, examples):
        doc = next(docs)
        self._check_supervised(doc["labels"], doc["attention_mask"])
        return doc

    monkeypatch.setattr(UnslothVisionDataCollator, "_collate_unpacked", collate)
    monkeypatch.setattr(
        _UnslothVisionDataCollatorBase,
        "_check_supervised",
        lambda self, labels, attention_mask = None: seen.append(labels.clone()),
    )
    collator = _collator(ignore_index = -100, train_on_responses_only = lambda batch: batch)
    out = collator([{}, {}])
    # One check, over both documents: the empty first one alone would read as an unsupervised batch.
    assert len(seen) == 1 and seen[0].shape == (2, 3)
    assert seen[0][0].eq(-100).all() and seen[0][1, :2].tolist() == [4, 5]
    assert out["packed_seq_lengths"].tolist() == [3, 2]


def _trainer(cp_enabled = False):
    return SimpleNamespace(
        accelerator = SimpleNamespace(parallelism_config = SimpleNamespace(cp_enabled = cp_enabled))
    )


def test_packed_collation_yields_to_eval_logits_and_context_parallelism(monkeypatch):
    from unsloth.trainer import _collator_packing_conflict

    # The trainer's own for_inference() leaves this set after __init__; only the pre-init read counts.
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")
    assert _collator_packing_conflict(_trainer(), False) is None
    assert "prediction row" in _collator_packing_conflict(_trainer(), True)
    assert "context parallelism" in _collator_packing_conflict(_trainer(cp_enabled = True), False)
    assert _collator_packing_conflict(SimpleNamespace(), False) is None


def test_a_forward_without_packed_seq_lengths_turns_the_collator_off(monkeypatch):
    from unsloth.trainer import _collator_packing_conflict
    assert "packed_seq_lengths" in _collator_packing_conflict(_trainer(), False, True)


@pytest.mark.parametrize("getter", ["get_eval_dataloader", "get_test_dataloader"])
def test_evaluation_dataloaders_are_built_from_an_unpacked_collator(getter):
    from unsloth.trainer import _unpacked_for_evaluation

    collator = _collator()
    trainer = SimpleNamespace(data_collator = collator)
    trainer.get_eval_dataloader = lambda dataset = None: trainer.data_collator
    trainer.get_test_dataloader = lambda dataset: trainer.data_collator
    _unpacked_for_evaluation(trainer)
    used = getattr(trainer, getter)([])
    assert used is not collator and used.padding_free is False
    assert trainer.data_collator is collator and collator.padding_free is True

    # train_on_responses_only(trainer) puts a masking copy in its place after __init__.
    masked = _collator(train_on_responses_only = lambda batch: batch)
    trainer.data_collator = masked
    used = getattr(trainer, getter)([])
    assert used.padding_free is False
    assert used.train_on_responses_only is masked.train_on_responses_only
    assert trainer.data_collator is masked and masked.padding_free is True

    # Any other collator is the user's own and is used as is, also one with a padding_free of its own.
    for other in (_collator(padding_free = False), SimpleNamespace(padding_free = True)):
        trainer.data_collator = other
        assert getattr(trainer, getter)([]) is other


@pytest.mark.parametrize("ranks", [(3, 2), (2, 3)])
def test_media_rank_mismatch_raises_the_rank_error_in_any_order(ranks):
    docs = [_image([9, 1], 1, 6), _image([9, 2], 1, 6)]
    for d, rank in zip(docs, ranks):
        if rank == 2:
            d["pixel_values"] = d["pixel_values"][:, :, 0]
    with pytest.raises(ValueError, match = "pixel_values rank differs"):
        pack_multimodal_documents(docs)


def _all_padded(length = 2):
    d = _text([0] * length)
    d["attention_mask"] = torch.zeros_like(d["input_ids"])
    return d


def test_boundary_labels_handle_zero_length_documents():
    trailing = pack_multimodal_documents([_text([1, 2, 3]), _all_padded()])
    assert trailing["input_ids"].tolist() == [[1, 2, 3]]
    assert trailing["labels"].tolist() == [[1, 2, 3]]
    assert trailing["packed_seq_lengths"].tolist() == [3, 0]

    leading = pack_multimodal_documents([_all_padded(), _text([1, 2, 3])])
    assert leading["input_ids"].tolist() == [[1, 2, 3]]
    assert leading["labels"].tolist() == [[1, 2, 3]]
    assert leading["packed_seq_lengths"].tolist() == [0, 3]

    middle = pack_multimodal_documents([_text([1, 2, 3]), _all_padded(), _text([4, 5])])
    assert middle["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert middle["labels"].tolist() == [[1, 2, 3, -100, 5]]
    assert middle["packed_seq_lengths"].tolist() == [3, 0, 2]

    all_empty = pack_multimodal_documents([_all_padded(), _all_padded()])
    assert all_empty["input_ids"].shape == (1, 0)
    assert all_empty["labels"].shape == (1, 0)
    assert all_empty["packed_seq_lengths"].tolist() == [0, 0]


def test_mrope_documents_handle_zero_length_documents():
    from unsloth.utils.mm_packing import _DocumentRopeIndex

    class _StrictEmptyQwenVL(_FakeQwenVL):
        def get_rope_index(
            self,
            input_ids,
            image_grid_thw = None,
            video_grid_thw = None,
            attention_mask = None,
        ):
            if input_ids.shape[1] == 0:
                raise ValueError("max() iterable argument is empty")
            return super().get_rope_index(
                input_ids,
                image_grid_thw = image_grid_thw,
                video_grid_thw = video_grid_thw,
                attention_mask = attention_mask,
            )

    model = _StrictEmptyQwenVL()
    rope_index = _DocumentRopeIndex(model.get_rope_index, model.config)

    a = _qwen_image([1, 9, 2], 4, [1, 2, 2])
    b = _text([4, 5])

    ref_single = pack_multimodal_documents([a], rope_index = rope_index)
    trailing = pack_multimodal_documents([a, _all_padded()], rope_index = rope_index)
    leading = pack_multimodal_documents([_all_padded(), a], rope_index = rope_index)
    assert trailing["labels"].tolist() == ref_single["labels"].tolist()
    assert trailing["position_ids"].tolist() == ref_single["position_ids"].tolist()
    assert trailing["packed_seq_lengths"].tolist() == [3, 0]
    assert leading["labels"].tolist() == ref_single["labels"].tolist()
    assert leading["position_ids"].tolist() == ref_single["position_ids"].tolist()
    assert leading["packed_seq_lengths"].tolist() == [0, 3]

    ref_pair = pack_multimodal_documents([a, b], rope_index = rope_index)
    middle = pack_multimodal_documents([a, _all_padded(), b], rope_index = rope_index)
    assert middle["labels"].tolist() == ref_pair["labels"].tolist()
    assert middle["position_ids"].tolist() == ref_pair["position_ids"].tolist()
    assert middle["packed_seq_lengths"].tolist() == [3, 0, 2]

    all_empty = pack_multimodal_documents([_all_padded(), _all_padded()], rope_index = rope_index)
    assert all_empty["position_ids"].shape == (4, 1, 0)
    assert all_empty["position_ids"].dtype == torch.long
    assert all_empty["packed_seq_lengths"].tolist() == [0, 0]
