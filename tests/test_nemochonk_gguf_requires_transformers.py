# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re

import pytest
import transformers
from packaging.version import Version

import unsloth  # noqa: F401


@pytest.mark.skipif(
    Version(transformers.__version__) >= Version("5.18.0"), reason = "this transformers reads it"
)
def test_packed_gguf_names_the_transformers_it_needs(tmp_path):
    gguf = pytest.importorskip("gguf")
    import numpy as np

    path = tmp_path / "tiny.gguf"
    writer = gguf.GGUFWriter(str(path), "nemochonk")
    writer.add_uint32("nemochonk.block_count", 1)
    writer.add_tensor("output_norm.weight", np.zeros(4, dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    from unsloth import FastLanguageModel

    with pytest.raises(Exception) as error:
        FastLanguageModel.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf", gguf_packed = True)
    assert re.search(r"transformers.*5\.18", str(error.value), re.S), repr(error.value)
