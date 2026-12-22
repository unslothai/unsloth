# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Memory estimates must price the attention a model trains with, not the name it was resolved to."""

import pytest

from unsloth.models._utils import attention_used_in_training


@pytest.fixture(autouse = True)
def _default_switches(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ENABLE_FLEX_ATTENTION", raising = False)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)


def test_families_whose_eager_attention_is_replaced():
    assert attention_used_in_training("gpt_oss", "eager") == "flex_attention"
    assert attention_used_in_training("gemma3", "eager") == "sdpa"
    assert attention_used_in_training("gemma3_text", "eager") == "sdpa"


@pytest.mark.parametrize("model_type", ["gemma3n", "deepseek_v4", "llama", None])
def test_a_real_eager_model_stays_eager(model_type):
    assert attention_used_in_training(model_type, "eager") == "eager"


@pytest.mark.parametrize("name", ["sdpa", "flash_attention_2", "flex_attention"])
def test_other_names_are_kept(name):
    assert attention_used_in_training("gpt_oss", name) == name


@pytest.mark.parametrize(
    "switch, value",
    [
        ("UNSLOTH_ENABLE_FLEX_ATTENTION", "0"),
        ("UNSLOTH_COMPILE_DISABLE", "1"),
        ("UNSLOTH_COMPILE_DISABLE", "partial"),
    ],
)
def test_gpt_oss_without_the_patch_is_eager(monkeypatch, switch, value):
    monkeypatch.setenv(switch, value)
    assert attention_used_in_training("gpt_oss", "eager") == "eager"
