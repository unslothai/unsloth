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

"""The dequantized dense base of a packed GGUF model (merged_16bit, the LoRA merge base, the GGUF re-export) must
carry the frozen n-gram / engram table read from the GGUF, decoded, so the saved model reloads with the same rows."""

import json
import os
import sys

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _saved(directory):
    index = json.load(open(os.path.join(directory, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for name, fn in index.items():
        with safe_open(os.path.join(directory, fn), "pt") as f:
            out[name] = f.get_tensor(name)
    return out


def _reload_matches(model, directory, vocab, token_map):
    from transformers import AutoModelForCausalLM

    ids = torch.randint(3, vocab, (1, 12), generator = torch.Generator().manual_seed(5))
    with torch.no_grad():
        want = model(input_ids = ids).logits.float()
    for mode in ("gpu", "disk"):
        previous = os.environ.get("UNSLOTH_FROZEN_TABLE")
        os.environ["UNSLOTH_FROZEN_TABLE"] = mode
        try:
            loaded = AutoModelForCausalLM.from_pretrained(directory, dtype = torch.float32).eval()
        finally:
            if previous is None:
                os.environ.pop("UNSLOTH_FROZEN_TABLE", None)
            else:
                os.environ["UNSLOTH_FROZEN_TABLE"] = previous
        if token_map is not None:
            loaded.bind_token_map(token_map)
        with torch.no_grad():
            got = loaded(input_ids = ids).logits.float()
        assert float((got - want).abs().max() / want.abs().max()) < 1e-4, mode


def test_deepseek_v41_dense_base_keeps_the_engram_tables(tmp_path):
    import test_gguf_packed_deepseek_v41 as t

    t._skip_unless_supported()
    from unsloth.models import gguf_packed as gp

    paths, dense, engram_rows, config = t._build(tmp_path)
    model = t._gguf_load(paths)
    out = str(tmp_path / "dense_base")
    gp.write_gguf_dense_base(model, out)
    saved = _saved(out)
    for layer_id in engram_rows:
        key = f"model.engram_tables.{layer_id}.weight"
        assert key in saved, sorted(k for k in saved if "engram" in k)
        live = model.model.engram_tables[str(layer_id)]._decode_all()
        assert torch.equal(saved[key].float(), live.float()), key
    _reload_matches(model, out, t._VOCAB, t._TOKEN_MAP)


def test_qwen4exp_dense_base_keeps_the_ngram_table(tmp_path):
    import test_gguf_packed_qwen4exp as t

    t._skip_unless_supported()
    import unsloth  # noqa: F401
    from unsloth.models import gguf_packed as gp

    config, reference, state, tensors = t._build()
    kv, _ = t._metadata(config, reference)
    paths = t._write_split(tmp_path, kv, tensors)
    model = t._gguf_load(paths)
    out = str(tmp_path / "dense_base")
    gp.write_gguf_dense_base(model, out)
    saved = _saved(out)
    table_name = next(n for n in state if n.endswith("ngram_embedding.weight"))
    ngram = next(m for m in model.modules() if hasattr(m, "ngram_heads_offsets"))
    assert table_name in saved, sorted(k for k in saved if "ngram" in k)
    assert torch.equal(saved[table_name].float(), ngram.ngram_embedding._decode_all().float())
    assert [k for k in saved if "ngram_embedding" in k and k.endswith("weight")] == [table_name]
    _reload_matches(t._dense_experts(model), out, t._VOCAB, None)


def test_dense_base_refuses_a_table_too_big_for_ram_before_writing(tmp_path, monkeypatch):
    import test_gguf_packed_qwen4exp as t

    t._skip_unless_supported()
    import unsloth  # noqa: F401
    from unsloth.models import gguf_packed as gp
    from unsloth_zoo import frozen_table_store

    config, reference, state, tensors = t._build()
    kv, _ = t._metadata(config, reference)
    model = t._gguf_load(t._write_split(tmp_path, kv, tensors))
    monkeypatch.setattr(frozen_table_store, "_available_host_bytes", lambda: 1024)
    out = tmp_path / "dense_base"
    with pytest.raises(RuntimeError, match = "free host RAM"):
        gp.write_gguf_dense_base(model, str(out), max_shard_bytes = 1)
    assert not list(out.glob("*.safetensors"))


def test_dense_base_decodes_a_frozen_table_in_byte_bounded_tiles(tmp_path, monkeypatch):
    # Each decoder call returns at most _FROZEN_EXPORT_TILE_BYTES of rows (at least one), not up to 2**20 rows.
    import torch.nn as nn
    from safetensors.torch import save_file

    from unsloth.models import gguf_packed as gp
    from unsloth_zoo.frozen_table_store import FrozenTableStore, UnslothFrozenTableEmbedding

    table = torch.randn(19, 16).to(torch.bfloat16)
    path = str(tmp_path / "table.safetensors")
    save_file({"emb.weight": table}, path)
    module = UnslothFrozenTableEmbedding(19, 16, dtype = torch.bfloat16, table_name = "emb")
    module.frozen_table_store = FrozenTableStore.from_checkpoint(
        path, {"weight": ["emb.weight"]}, mode = "disk"
    )
    module.export_decoded = "weight"
    base = nn.Module()
    base.emb = module
    sizes = []
    gather = module.frozen_table_store.gather

    def counted(ids, *args, **kwargs):
        sizes.append(ids.numel())
        return gather(ids, *args, **kwargs)

    monkeypatch.setattr(module.frozen_table_store, "gather", counted)
    for limit, want in ((256, [8, 8, 3]), (1, [1] * 19)):
        sizes.clear()
        monkeypatch.setattr(gp, "_FROZEN_EXPORT_TILE_BYTES", limit, raising = False)
        items = dict(gp._base_state_items(base, torch.bfloat16))
        assert sizes == want
        assert torch.equal(items["emb.weight"], table)
    module.frozen_table_store.close()
