# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Document search with the folder of a LoRA the user trained uses that LoRA; this process never imports unsloth."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("peft")
pytest.importorskip("transformers")

BACKEND = Path(__file__).resolve().parents[1]

_RUN = r"""
import json, sys
from pathlib import Path
sys.modules["torchao"] = None  # not needed here, and an older PEFT stops at a newer torchao
import peft, torch, transformers

backend, root, kind = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path[:0] = [backend, str(Path(backend).parents[1])]  # Studio finds unsloth/import_fixes.py through the path
torch.manual_seed(0)
config = transformers.BertConfig(vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 2,
    num_attention_heads = 2, max_position_embeddings = 32, initializer_range = 0.3)
transformers.BertModel(config).save_pretrained(root / "base")
extra = {"dora": dict(use_dora = True), "copy": dict(modules_to_save = ["pooler"]), "lora": {}}[kind]
model = peft.get_peft_model(transformers.AutoModel.from_pretrained(root / "base"),
    peft.LoraConfig(r = 2, target_modules = ["query", "value"], **extra))
with torch.no_grad():
    for p in model.parameters():
        if p.requires_grad:
            p.add_(torch.randn_like(p) * 0.3)
model.eval().save_pretrained(root / "lora")

from utils.transformers_backports import restore_adapter_loading
restore_adapter_loading()
try:
    loaded = transformers.AutoModel.from_pretrained(root / "lora").eval()
except ImportError as error:
    if not (error.name or "").startswith("peft."):
        raise
    print("RESULT null")  # this Transformers reads no LoRA folder with a PEFT this old
    sys.exit()
ids = torch.arange(1, 9)[None]
with torch.no_grad():
    want, got = model(input_ids = ids), loaded(input_ids = ids)
off = max(float((a - b).abs().max()) for a, b in zip(want[:2], got[:2]))
print("RESULT " + json.dumps([off, "unsloth" in sys.modules]))
"""


@pytest.mark.parametrize("kind", ["lora", "dora", "copy"])
def test_the_trained_lora_is_used(tmp_path, kind):
    run = subprocess.run(
        [sys.executable, "-c", _RUN, str(BACKEND), str(tmp_path), kind],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, run.stdout[-1500:] + run.stderr[-3000:]
    result = json.loads(lines[-1][len("RESULT ") :])
    if result is None:
        pytest.skip("this Transformers needs a newer PEFT for any LoRA folder")
    off, imported = result
    assert off < 1e-5
    assert not imported


def test_the_embedder_asks_for_it():
    source = (BACKEND / "core" / "rag" / "embeddings.py").read_text(encoding = "utf-8")
    assert source.index("restore_adapter_loading()") < source.index(
        "SentenceTransformer(load_target"
    )
