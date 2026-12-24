# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""An SFT step with images but without the processor's image marks gets the right marks, not zeros."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

IMAGE, VIDEO = 60, 61
IDS = torch.tensor([[5, 62, IMAGE, IMAGE, IMAGE, IMAGE, 63, 7, 8, 9]])
SIZE = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2)


def _gemma3():
    module = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    from transformers import Gemma3Config

    config = Gemma3Config(
        text_config = dict(
            SIZE, num_key_value_heads = 1, head_dim = 16, vocab_size = 64, sliding_window = 16
        ),
        vision_config = dict(SIZE, image_size = 28, patch_size = 14),
        mm_tokens_per_image = 4,
        image_token_index = IMAGE,
    )
    torch.manual_seed(0)
    pixels = torch.rand(1, 3, 28, 28, generator = torch.Generator().manual_seed(1))
    return module, module.Gemma3ForConditionalGeneration(config), dict(pixel_values = pixels)


def _gemma4():
    module = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    from transformers import Gemma4Config

    config = Gemma4Config(
        text_config = dict(
            SIZE,
            num_key_value_heads = 1,
            head_dim = 16,
            vocab_size = 64,
            vocab_size_per_layer_input = 64,
            hidden_size_per_layer_input = 0,
            sliding_window = 16,
            layer_types = ["sliding_attention", "full_attention"],
            use_bidirectional_attention = "vision",
        ),
        vision_config = dict(
            SIZE,
            num_key_value_heads = 1,
            head_dim = 16,
            patch_size = 4,
            pooling_kernel_size = 2,
            position_embedding_size = 16,
            default_output_length = 4,
        ),
        image_token_id = IMAGE,
        video_token_id = VIDEO,
        boi_token_id = 62,
        eoi_token_id = 63,
        audio_token_id = 59,
    )
    torch.manual_seed(0)
    side = torch.arange(4)
    where = torch.stack(torch.meshgrid(side, side, indexing = "xy"), -1).reshape(1, 16, 2)
    pixels = torch.rand(1, 16, 48, generator = torch.Generator().manual_seed(1))
    model = module.Gemma4ForConditionalGeneration(config)
    return module, model, dict(pixel_values = pixels, image_position_ids = where)


@pytest.mark.parametrize(
    "build, name", [(_gemma3, "token_type_ids"), (_gemma4, "mm_token_type_ids")]
)
def test_an_image_step_without_marks_gets_those_of_its_image_tokens(build, name):
    from unsloth.models._utils import _unsloth_pre_compute_loss

    module, model, images = build()
    model.train()
    seen = []

    class Trainer:
        args = SimpleNamespace(gradient_accumulation_steps = 1)
        model_accepts_loss_kwargs = True

        def _old_compute_loss(self, model, inputs, *args, **kwargs):
            seen.append(dict(inputs))
            return torch.tensor(0.0)

    def step(
        ids,
        model = model,
        **extra,
    ):
        batch = dict(input_ids = ids, attention_mask = torch.ones_like(ids), **extra)
        _unsloth_pre_compute_loss(Trainer(), model, dict(batch))
        return batch, seen.pop().get(name)

    batch, marks = step(IDS, **images)
    expected = [[0, 0, 1, 1, 1, 1, 0, 0, 0, 0]]
    assert marks.tolist() == expected
    assert step(IDS, SimpleNamespace(module = model), **images)[1].tolist() == expected  # DDP
    own = torch.zeros_like(IDS)
    assert step(IDS, **images, **{name: own})[1] is own
    text = step(torch.tensor([[5, 7, 8, 9]]))[1]
    if hasattr(module, "create_causal_mask_mapping"):
        assert text.tolist() == [[0, 0, 0, 0]]
    else:
        assert text is None

    model.eval()
    assert step(IDS, **images)[1].tolist() == expected
    assert step(torch.tensor([[5, 7, 8, 9]]))[1] is None
    zeros = model(**batch, **{name: torch.zeros_like(IDS)}).logits
    assert not torch.allclose(zeros, model(**batch, **{name: marks}).logits)  # another mask
