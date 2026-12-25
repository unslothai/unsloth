# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FastFlowLM Q4NX for AMD Ryzen AI NPUs; no torch/unsloth imports, converts GGUF directly."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

from loggers import get_logger
from utils import gguf_dims

logger = get_logger(__name__)

SOURCE_QUANTS = ("q4_0", "q4_1", "q4_k_m")
# Tried first: what each converter packs as is for its models; anything else is rounded again.
DIRECT_QUANTS = {"q4nx": ("q4_0", "q4_1"), "q4k": ("q4_k_m",)}
# Loaded beside model.q4nx; FLM hard-exits without tokenizer_config.json.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
# No config.json is written: without FLM's flm_version, FLM deletes the weights and re-pulls.
CONFIG_FILES = ("config.json", "generation_config.json")
CONVERTER_MODULES = ("torch", "gguf", "einops", "safetensors", "numpy", "mpmath")
# The source GGUF's architecture and geometry, which the NPU picker matches to FastFlowLM kernels.
SOURCE_FILE = "q4nx_source.json"


def _installer():
    studio_dir = Path(__file__).resolve().parents[3]
    if str(studio_dir) not in sys.path:
        sys.path.insert(0, str(studio_dir))
    import install_q4nx_converter

    return install_q4nx_converter


def source_ggufs(ggufs: List[str], quant_methods: List[str]) -> List[str]:
    """Selected source quants to try in order: the ones the architecture's converter packs as is first."""
    candidates = [
        (quant, path)
        for quant in quant_methods
        if quant in SOURCE_QUANTS
        for path in ggufs
        if os.path.basename(path).lower().endswith(f".{quant}.gguf")
    ]
    if not candidates:
        return []
    converter = _installer().converter_for_architecture(_gguf_architecture(candidates[0][1]))
    direct = DIRECT_QUANTS[converter]
    return [path for quant, path in sorted(candidates, key = lambda c: c[0] not in direct)]


def require_converter_deps() -> None:
    """Raise before any download when this env cannot run the converter (e.g. --no-torch)."""
    missing = [m for m in CONVERTER_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError(
            f"The Q4NX converter needs {', '.join(missing)}, which this Unsloth Studio install "
            "lacks (a GGUF-only install has no torch)."
        )


# Header scans: gguf.GGUFReader parses every vocab array.
def _gguf_architecture(gguf_path: str) -> str:
    from utils.models.gguf_metadata import read_gguf_architecture
    return read_gguf_architecture(str(gguf_path)) or ""


# ggml-org/llama.cpp#32102 merges these; the pinned q4k converter drops them and exits 0.
_MERGED_LINEAR_ATTENTION = (".attn_qkv_gate.weight", ".ssm_beta_alpha.weight")


def _has_merged_linear_attention(gguf_path: str) -> bool:
    import gguf
    return any(
        t.name.endswith(_MERGED_LINEAR_ATTENTION) for t in gguf.GGUFReader(gguf_path).tensors
    )


class SourceMismatch(RuntimeError):
    """The GGUF holds blocks the converter would pack in a layout the model does not read."""


_MISMATCH_EXIT = 3
# Q4_0/Q4_1/Q8_0 (q4k: Q4_K) are packed as is; a FLM config mismatch decodes as noise: refuse.
_GUARD = f"""
from gguf import GGMLQuantizationType as T
from q4nx.gguf_tensor import GGUFTensor
_quant = (T.Q4_0, T.Q4_1, T.Q4_K, T.Q8_0)
_unpack = GGUFTensor.unpack

def _checked_unpack(self, target):
    packed = self.get_used_quantization_type(target)
    if target in _quant and packed in _quant and packed != target:
        print(
            f"{{self.name}} is {{packed.name}}, which the Q4NX converter packs as is into a model "
            f"that reads {{target.name}} there, so FastFlowLM would read noise. Convert a Q4_K_M "
            f"GGUF instead{{'' if target == T.Q4_K else ' or a ' + target.name + ' one'}}.",
            file = sys.stderr,
        )
        sys.exit({_MISMATCH_EXIT})
    return _unpack(self, target)

GGUFTensor.unpack = _checked_unpack
"""
# The converter runs in its own process: it needs the padded-shape patch too.
_READ_PADDED = f"exec(open({str(Path(gguf_dims.__file__))!r}, encoding = 'utf-8').read()); read_padded_ggufs()\n"
# convert.py's __main__ overwrites sys.argv and importing it first is circular. argv[3] names the
# family: q4k sizes Qwen3.5 by geometry only when general.name says Qwen3.x, a fine-tune's is "Model".
_RUN_CONVERTER = (
    "import sys; from q4nx import create_converter; family = ''\n"
    + _READ_PADDED
    + _GUARD
    + "if len(sys.argv) > 3:\n"
    "    from gguf import GGUFReader; from q4nx.constants import ModelArchNames\n"
    "    from q4nx.model_converter import _resolve_qwen35\n"
    "    family = ModelArchNames[_resolve_qwen35(GGUFReader(sys.argv[1]), sys.argv[3], None)][0]\n"
    "create_converter(sys.argv[1], family).convert(q4nx_path = sys.argv[2], weights_type = 'language')"
)
# MiniCPM-V 4.6 also exports as qwen35, so the HF config decides, not the GGUF.
_QWEN35_MODEL_TYPES = ("qwen3_5", "qwen3_5_text")


def _family_hint(architecture: str, config: Optional[dict]) -> Optional[str]:
    if architecture == "qwen35" and (config or {}).get("model_type") in _QWEN35_MODEL_TYPES:
        return "Qwen3.5"
    return None


@contextlib.contextmanager
def staged_output(out_dir: Path):
    """Build in a fresh folder; out_dir is replaced only on success, so the old export stays."""

    # Only the save directory is account-checked; a planted symlink here would redirect writes.
    def refuse_symlink():
        if out_dir.is_symlink():
            raise RuntimeError(f"Refusing to write Q4NX output through the symlink {out_dir}")

    refuse_symlink()
    out_dir.parent.mkdir(parents = True, exist_ok = True)
    staging = Path(tempfile.mkdtemp(prefix = f".{out_dir.name}-", dir = out_dir.parent))
    try:
        yield staging
        out_dir.mkdir(exist_ok = True)
        # Again at publish: the conversion is long enough for the folder to be swapped.
        refuse_symlink()
        # The last model's companions must not survive beside the new weights (REAP's report
        # included: a pruned conversion stages a fresh one).
        for name in (
            "model.q4nx",
            *CONFIG_FILES,
            SOURCE_FILE,
            "reap_report.json",
            *TOKENIZER_FILES,
        ):
            (out_dir / name).unlink(missing_ok = True)
        for path in staging.iterdir():
            os.replace(path, out_dir / path.name)
    finally:
        shutil.rmtree(staging, ignore_errors = True)


# The converter configures these by name alone, so they stay checked when FastFlowLM's table is unknown.
_FIXED_CONFIG_SHAPES = {"qwen35moe": {(40, 2048, 256): "Qwen3.6-35B-A3B"}}
_GEOMETRY_KEYS = frozenset(
    {"block_count", "embedding_length", "expert_count", "nextn_predict_layers"}
)


def require_npu_geometry(gguf_path: str) -> None:
    """Refuse a GGUF of a size FastFlowLM cannot run on the NPU, before installing the converter."""
    from utils.models.gguf_metadata import _parse_gguf_arch_uints, read_gguf_general_metadata

    general = read_gguf_general_metadata(gguf_path) or {}
    arch = (general.get("general.architecture") or "").lower()
    from core.inference.npu_compat import runnable_shapes

    # None until FastFlowLM's table is read. Shapes, not architectures: any qwen35moe gets the 35B-A3B config.
    runnable = runnable_shapes()
    # Omni is matched by name in the converter and has no published catalog config.
    names = (general.get(k, "").lower() for k in ("general.basename", "general.name"))
    if not arch or (arch == "qwen35" and any("omni" in n for n in names)):
        return
    if runnable is None:
        if arch not in _FIXED_CONFIG_SHAPES:
            return
        runnable = _FIXED_CONFIG_SHAPES
    shapes = runnable.get(arch)
    if not shapes:
        raise RuntimeError(
            f"This {arch} model cannot be exported for the AMD NPU: the installed FastFlowLM "
            f"has no NPU kernels for the {arch} architecture."
        )
    dims = _parse_gguf_arch_uints(gguf_path, _GEOMETRY_KEYS) or {}
    if "block_count" not in dims or "embedding_length" not in dims:
        return
    # The MTP block is not a decoder layer FLM runs (the converter subtracts it too).
    layers = dims["block_count"] - dims.get("nextn_predict_layers", 0)
    hidden = dims["embedding_length"]
    experts = dims.get("expert_count", 0)
    if (layers, hidden, experts) in shapes:
        return
    nearest = sorted(shapes, key = lambda s: (abs(s[1] - hidden), abs(s[0] - layers)))
    shape = f"{layers} layers, hidden size {hidden}" + (f", {experts} experts" if experts else "")
    raise RuntimeError(
        f"This {arch} model ({shape}) cannot be exported for the AMD NPU: FastFlowLM's Q4NX "
        f"converter and NPU kernels cover only these {arch} sizes, nearest first: "
        f"{', '.join(shapes[s] for s in nearest)}."
    )


def convert_gguf_to_q4nx(
    gguf_path: str,
    out_dir: Path,
    config: Optional[dict] = None,
) -> None:
    from utils.paths.storage_roots import studio_root

    require_converter_deps()
    require_npu_geometry(gguf_path)
    installer = _installer()
    architecture = _gguf_architecture(gguf_path)
    name = installer.converter_for_architecture(architecture)
    family = _family_hint(architecture, config) if name == "q4k" else None
    if name == "q4k" and _has_merged_linear_attention(gguf_path):
        raise RuntimeError(
            f"{os.path.basename(gguf_path)} stores Qwen3.5's linear-attention weights merged, "
            "which the Q4NX converter cannot read yet (it would write a model missing them)."
        )
    script = installer.install(studio_root() / "q4nx_converter", name = name)
    out_dir.mkdir(parents = True, exist_ok = True)
    logger.info(
        f"Converting {os.path.basename(gguf_path)} to Q4NX ({name}) for the AMD NPU in {out_dir}"
    )
    from utils.child_stdio import utf8_child_env
    from utils.process_lifetime import child_popen_kwargs, spawn_on_lifetime_thread
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    # Dies with its parent: a cancelled export's worker must not leave a converter holding a model.
    process = spawn_on_lifetime_thread(
        lambda: subprocess.Popen(
            [
                sys.executable,
                "-c",
                _RUN_CONVERTER,
                gguf_path,
                str(out_dir),
                *([family] if family else []),
            ],
            cwd = str(script.parent),
            env = utf8_child_env(),
            stderr = subprocess.PIPE,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            **windows_hidden_subprocess_kwargs(),
            **child_popen_kwargs(),
        )
    )
    _, stderr = process.communicate()
    if process.returncode != 0:
        tail = (stderr or "").strip().splitlines()
        if process.returncode == _MISMATCH_EXIT and tail:
            raise SourceMismatch(tail[-1])
        raise RuntimeError(
            f"The Q4NX converter exited with code {process.returncode}"
            + (f": {tail[-1]}" if tail else "")
        )
    if not (out_dir / "model.q4nx").is_file():
        raise RuntimeError(f"The Q4NX converter wrote no model.q4nx to {out_dir}")
    write_source_record(gguf_path, out_dir, architecture)


def write_source_record(gguf_path: str, out_dir: Path, architecture: str) -> None:
    from utils.models.gguf_metadata import _parse_gguf_arch_uints

    keys = frozenset({"block_count", "embedding_length", "expert_count", "nextn_predict_layers"})
    geometry = _parse_gguf_arch_uints(gguf_path, keys) or {}
    record = {"architecture": architecture, "gguf": os.path.basename(gguf_path), **geometry}
    (out_dir / SOURCE_FILE).write_text(json.dumps(record, indent = 2) + "\n", encoding = "utf-8")


def _fetch_base_file(base_model: str, name: str, token) -> Optional[Path]:
    local = Path(base_model).expanduser()
    if local.is_dir():
        from core.training.account_jobs import account_path

        candidate = local / name
        if not candidate.is_file():
            return None
        # Only the folder was account-checked; a file in it may link to another account's.
        account_path(candidate)
        return candidate
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return Path(hf_hub_download(base_model, name, token = token))
    except EntryNotFoundError:
        return None


def _gguf_chat_template(gguf_path: Path) -> Optional[str]:
    from utils.models.gguf_metadata import read_gguf_chat_template
    return read_gguf_chat_template(str(gguf_path))


def _token_ids(value) -> List[int]:
    values = value if isinstance(value, list) else [value]
    return [v for v in values if isinstance(v, int) and not isinstance(v, bool)]


def _vocab_id(tokenizer_json: dict, token) -> Optional[int]:
    if isinstance(token, dict):
        token = token.get("content")
    if not isinstance(token, str):
        return None
    for added in tokenizer_json.get("added_tokens") or []:
        if added.get("content") == token:
            return added.get("id")
    vocab = (tokenizer_json.get("model") or {}).get("vocab")
    if isinstance(vocab, dict):
        return vocab.get(token)
    if isinstance(vocab, list):
        for index, entry in enumerate(vocab):
            if isinstance(entry, (list, tuple)) and entry and entry[0] == token:
                return index
    return None


def write_flm_tokenizer_config(out_dir: Path, *configs: Optional[dict]) -> None:
    """Adds eos_token_id array and bos_token_id for FastFlowLM; Llama 3.2 stops 128001, 128008, 128009."""
    path = out_dir / "tokenizer_config.json"
    tokenizer_config = json.loads(path.read_text(encoding = "utf-8"))
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer_json = (
        json.loads(tokenizer_path.read_text(encoding = "utf-8")) if tokenizer_path.is_file() else {}
    )
    expanded_configs = []
    for config in configs:
        if isinstance(config, dict):
            expanded_configs.append(config)
            text_config = config.get("text_config")
            if isinstance(text_config, dict):
                expanded_configs.append(text_config)
    eos = _token_ids(_vocab_id(tokenizer_json, tokenizer_config.get("eos_token")))
    eos += _token_ids(tokenizer_config.get("eos_token_id"))
    for config in expanded_configs:
        eos += _token_ids(config.get("eos_token_id"))
    if not eos:
        raise RuntimeError("FastFlowLM needs the end-of-sequence token id, and none was found.")
    tokenizer_config["eos_token_id"] = list(dict.fromkeys(eos))
    if tokenizer_config.get("bos_token") is not None and not _token_ids(
        tokenizer_config.get("bos_token_id")
    ):
        bos = _token_ids(_vocab_id(tokenizer_json, tokenizer_config["bos_token"]))
        for config in expanded_configs:
            bos += _token_ids(config.get("bos_token_id"))
        if not bos:
            raise RuntimeError("FastFlowLM needs the bos_token id, and none was found.")
        tokenizer_config["bos_token_id"] = bos[0]
    path.write_text(
        json.dumps(tokenizer_config, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8"
    )


# One conversion at a time: each holds a whole model in RAM, and retries must not interleave.
_CONVERT_LOCK = threading.Lock()


def _read_json(path: Optional[Path]) -> Optional[dict]:
    return json.loads(path.read_text(encoding = "utf-8")) if path is not None else None


def convert_existing_gguf(
    gguf_path: Path,
    base_model: str,
    save_directory: Path,
    token = None,
) -> Path:
    """Converts a GGUF on disk; config and tokenizer files come from base_model, the original non-GGUF Hub repo or local folder"""
    out_dir = Path(save_directory) / f"{gguf_path.stem}-q4nx"
    found = {
        name: _fetch_base_file(base_model, name, token)
        for name in (*CONFIG_FILES, *TOKENIZER_FILES)
    }
    if found["tokenizer_config.json"] is None:
        raise RuntimeError(f"{base_model} has no tokenizer_config.json, which FastFlowLM needs.")
    with _CONVERT_LOCK, staged_output(out_dir) as staging:
        convert_gguf_to_q4nx(str(gguf_path), staging, _read_json(found["config.json"]))
        for name in TOKENIZER_FILES:
            # The HF tokenizer.json replaces the one the converter rebuilds from the GGUF.
            if found[name] is not None:
                shutil.copyfile(found[name], staging / name)
        if found["chat_template.jinja"] is None:
            config = json.loads((staging / "tokenizer_config.json").read_text(encoding = "utf-8"))
            template = config.get("chat_template") or _gguf_chat_template(gguf_path)
            if template and not config.get("chat_template"):
                (staging / "chat_template.jinja").write_text(template, encoding = "utf-8")
        write_flm_tokenizer_config(staging, *(_read_json(found[name]) for name in CONFIG_FILES))
    return out_dir
