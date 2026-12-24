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

"""A NemoChonk GGUF on a transformers that cannot read its architecture: a worded refusal, not a KeyError."""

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
