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

"""Muse Glimmer 1.5 resident on CUDA drafts DFlash2 at depth 7; UNSLOTH_MUSE_DFLASH_DEEP=0 keeps 3."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from core.inference import llama_cpp as lc  # noqa: E402


def _n(
    monkeypatch,
    env = None,
    **kw,
):
    monkeypatch.setattr(lc, "_dflash_block_size", lambda path: 8)
    if env is None:
        monkeypatch.delenv(lc._DFLASH_MUSE_DEEP_ENV, raising = False)
    else:
        monkeypatch.setenv(lc._DFLASH_MUSE_DEEP_ENV, env)
    return lc._dflash_default_draft_n_max("x.gguf", **kw)


def test_muse_resident_cuda_drafts_seven(monkeypatch):
    assert _n(monkeypatch, backend = "cuda", spilled = False, muse = True) == 7


def test_kill_switch_keeps_three(monkeypatch):
    assert _n(monkeypatch, env = "0", backend = "cuda", spilled = False, muse = True) == 3


def test_other_targets_and_placements_unchanged(monkeypatch):
    assert _n(monkeypatch, backend = "cuda", spilled = False) == 3
    assert _n(monkeypatch, backend = "cuda", spilled = True, muse = True) == 3
    assert _n(monkeypatch, backend = "cuda", spilled = False, split = True, muse = True) == 3
    assert _n(monkeypatch, backend = "apu", spilled = False, muse = True) == 3
    assert _n(monkeypatch, backend = "unified", spilled = False, muse = True) == 5
