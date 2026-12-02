# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""DeepSeek-V4.1 on a packed GGUF trains eager by default: compiled, every layer type times packed quant layout is
its own graph (UD-IQ1_S: about an hour for the first step, then 215 s/step against 45 eager on an RTX PRO 6000).
UNSLOTH_DSV41_GGUF_COMPILE=1 keeps compile on; other loads are untouched."""

import pytest

loader = pytest.importorskip("unsloth.models.loader")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DSV41_GGUF_COMPILE", raising = False)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)


def test_packed_gguf_trains_eager(capsys):
    assert loader._dsv41_gguf_trains_eager(True)
    assert "DeepSeek-V4.1 GGUF trains without torch.compile" in capsys.readouterr().out


def test_not_packed_keeps_compile():
    assert not loader._dsv41_gguf_trains_eager(False)


def test_opt_in_keeps_compile(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DSV41_GGUF_COMPILE", "1")
    assert not loader._dsv41_gguf_trains_eager(True)


def test_already_disabled_is_quiet(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    assert loader._dsv41_gguf_trains_eager(True)
    assert capsys.readouterr().out == ""
    loader._set_partial_compile_disable()
    import os

    assert os.environ["UNSLOTH_COMPILE_DISABLE"] == "1"
