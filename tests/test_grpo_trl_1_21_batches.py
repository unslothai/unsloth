# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL 1.21 keeps the pictures of a GRPO batch as a list and drops multimodal_fields from its prompt methods."""

import ast
import functools
import inspect
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from unsloth.models import rl_replacements as R  # noqa: E402

IDS = torch.arange(12).view(3, 4)


def _trainer(seen):
    def _get_image_inputs(images, input_ids):
        seen.append(input_ids)
        rows = [row for row in images if row]
        return {
            "pixel_values": torch.ones(sum(map(len, rows)), 3),
            "mm_token_type_ids": input_ids % 2,
        }

    return types.SimpleNamespace(_get_image_inputs = _get_image_inputs)


def test_listed_pictures_become_the_tensors_the_loss_reads():
    seen = []
    source = {"images": [["a"], None, ["b", "c"]], "prompt_ids": IDS}
    made = R._unsloth_grpo_vision_inputs(
        R._unsloth_grpo_process_images(_trainer(seen), source, IDS)
    )
    assert made["pixel_values"].shape == (3, 3) and made["num_images"] == [1, 0, 2]
    assert torch.equal(made["mm_token_type_ids"], IDS % 2) and seen[0] is IDS
    assert set(source) == {"images", "prompt_ids"}


@pytest.mark.parametrize(
    "source",
    [
        {},
        {"images": None},
        {"images": [None, []]},
        {"images": [["a"]], "pixel_values": torch.ones(1, 3)},
    ],
)
def test_batches_without_pictures_or_with_their_tensors_stay(source):
    assert R._unsloth_grpo_process_images(_trainer(None), source, IDS) is source


def test_pictures_nobody_can_process_stop_the_run():
    with pytest.raises(RuntimeError, match = "train without them"):
        R._unsloth_grpo_process_images(types.SimpleNamespace(), {"images": [["a"]]}, IDS)


def test_both_scoring_paths_process_the_pictures():
    for build in (R.grpo_trainer_compute_loss, R.grpo_trainer__get_per_token_logps_and_entropies):
        assert "_unsloth_grpo_process_images(" in inspect.getsource(build)
    assert any("def _unsloth_grpo_process_images" in str(x) for x in R.RL_PRE_ITEMS["grpo_trainer"])


@pytest.mark.parametrize("key", ["num_images", "images"])
def test_the_batch_keeps_its_left_padding(key):
    source = f'        if images is not None:\n            output["{key}"] = {key}\n        return output\n'
    for change in R.RL_FUNCTIONS["grpo_trainer"]:
        source = change("_generate_and_score_completions", source)
    assert source.count('output["max_left_pad"]') == 1


@pytest.mark.parametrize("name", ["prompts", "prompt_group"])
def test_rows_keep_their_own_tools(name):
    call = f"tokenized = self.processing_class.apply_chat_template(\n    conversation={name},\n)"
    made = R.rl_trainer_row_tools_prompts("_tokenize_prompts", call)
    assert f"_unsloth_grpo_chat_template(self, prompts)(\n    conversation={name}," in made


class _Videos:
    video_token_id = 7
    calls = 0

    def apply_chat_template(self, conversation, **kwargs):
        self.calls += 1
        return {
            "pixel_values_videos": torch.arange(4.0 * len(conversation)).view(-1, 1),
            "video_grid_thw": torch.tensor([[1, 2, 2]] * len(conversation)),
        }


def _video_trainer(prompts):
    return types.SimpleNamespace(
        processing_class = _Videos(),
        use_vllm = False,
        accelerator = types.SimpleNamespace(device = torch.device("cpu")),
        _unsloth_video_prompts = prompts,
    )


def _video_prompts(names):
    return [[dict(role = "user", content = [dict(type = "video", video = name)])] for name in names]


def test_generation_gets_the_videos_of_every_row_and_scoring_the_same_ones():
    prompts = _video_prompts("aabb")
    trainer = _video_trainer(prompts)
    made = R._unsloth_grpo_generate_videos(trainer, torch.zeros(4, 3, dtype = torch.long))
    rows = made["pixel_values_videos"].view(4, 4).tolist()
    assert rows == [[0, 1, 2, 3]] * 2 + [[4, 5, 6, 7]] * 2 and len(made["video_grid_thw"]) == 4
    assert not {"num_videos", "video_bank_rows"} & set(made)
    scored = R._unsloth_grpo_video_batch(trainer, prompts)
    assert scored["num_videos"] == [1] * 4 and trainer.processing_class.calls == 1
    # Another rollout is decoded again.
    R._unsloth_grpo_video_batch(trainer, prompts)
    assert trainer.processing_class.calls == 2


def test_generation_without_videos_is_unchanged_and_tool_turns_are_refused():
    assert R._unsloth_grpo_generate_videos(types.SimpleNamespace(), IDS) == {}
    assert R._unsloth_grpo_generate_videos(_video_trainer(None), IDS) == {}
    with pytest.raises(NotImplementedError, match = "tools"):
        R._unsloth_grpo_generate_videos(_video_trainer(_video_prompts("aabb")), IDS)


def test_the_installed_trl_passes_videos_to_generation_and_through_the_shuffle():
    import importlib.util

    spec = importlib.util.find_spec("trl.trainer.grpo_trainer")
    source = Path(spec.origin).read_text(encoding = "utf-8")
    if 'output["images"] = images' not in source:
        pytest.skip("TRL below 1.21 passes the processor's tensors on")
    made = {}
    for node in ast.walk(ast.parse(source)):
        if getattr(node, "name", "") in ("_generate_single_turn", "_prepare_inputs"):
            text = "    " + ast.get_source_segment(source, node)
            for change in R.RL_FUNCTIONS["grpo_trainer"]:
                text = change(node.name, text)
            made[node.name] = text
    assert made["_generate_single_turn"].count("_unsloth_grpo_generate_videos(self") == 1
    assert "(_unsloth_grpo_split_vision_by_sample(generation_batch))" in made["_prepare_inputs"]
    assert "_unsloth_grpo_unsplit_vision(batch)" in made["_prepare_inputs"]


@pytest.mark.parametrize("fields", [True, False])
def test_cpu_prompt_ids_have_the_shape_trl_unpacks(fields):
    # Importing _cpu_init replaces modules for the whole process: take the one function.
    tree = ast.parse((Path(R.__file__).parents[1] / "_cpu_init.py").read_text(encoding = "utf-8"))
    install = next(
        x for x in tree.body if getattr(x, "name", "") == "_install_cpu_single_bos_prompts"
    )
    tokenize = lambda *a, **k: {"input_ids": [[1, 2]]}  # noqa: E731
    names = dict(
        functools = functools,
        inspect = inspect,
        _load_by_file = lambda *a: types.SimpleNamespace(tokenize_prompts = tokenize),
    )
    exec(compile(ast.Module([install], []), "_cpu_init.py", "exec"), names)

    class Trainer:
        processing_class = None

        def _tokenize_prompts(self, prompts):
            raise AssertionError

        if fields:

            def _generate_single_turn(
                self, prompt_ids, images, multimodal_fields, num_generations
            ): ...
        else:

            def _generate_single_turn(self, prompt_ids, images, num_generations): ...

    names["_install_cpu_single_bos_prompts"](Trainer)
    assert Trainer()._tokenize_prompts(["hi"]) == (
        ([[1, 2]], None, {}) if fields else ([[1, 2]], None)
    )
