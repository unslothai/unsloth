# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import math
import re
import struct
from dataclasses import dataclass, field
from typing import NamedTuple, Optional, Sequence
import os

from core.inference.lookup_tables import is_per_layer_embedding

logger = logging.getLogger(__name__)

# GGUF value type -> struct code; 8 is a string, 9 an array.
_SCALAR_CODES = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_MAX_LAYERS = 1 << 16

_NEMOTRON_H_ARCHS = frozenset({"nemotron_h", "nemotron_h_moe"})
_UNIFORM_KV_ARCHS = frozenset({"llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe"})
_QWEN_HYBRID_ARCHS = frozenset({"qwen35", "qwen35moe"})
_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

# Not ffn_routed_*: kimi-k3 reads it every token.
_MOE_EXPERT_RE = re.compile(r"^ffn_(up|gate|down|gate_up)_(exps|chexps)\.weight$")
_DENSE_FFN_RE = re.compile(r"^ffn_(up|gate|down)\.weight$")


@dataclass(frozen = True)
class BlockLayout:
    index: int
    spillable_bytes: int
    resident_bytes: int


@dataclass(frozen = True)
class ModelLayout:
    arch: str = ""
    n_layers: int = 0
    n_attention_layers: int = 0
    blocks: tuple[BlockLayout, ...] = field(default_factory = tuple)
    lm_head_bytes: int = 0
    # llama.cpp pins dev_input to CPU: never VRAM, but charged to host RAM
    token_embd_bytes: int = 0
    per_layer_embd_bytes: int = 0
    tensor_bytes: int = 0
    other_resident_bytes: int = 0
    # Attention cache for ONE token at f16, across the attention layers only.
    kv_bytes_per_token_f16: int = 0
    # Mamba conv/SSM state; context independent, and -ot never moves it.
    recurrent_bytes: int = 0
    n_ctx_train: int = 0
    is_moe: bool = False
    n_expert: int = 0
    n_expert_used: int = 0
    # Trailing nextn/MTP blocks dropped; an unbounded blk pattern would match them.
    has_excluded_blocks: bool = False
    # --spec-type draft-mtp loads these on the target, GPU first.
    excluded_block_bytes: int = 0
    # SWA: per-layer cache sizes differ, so a multi-device split abstains
    has_swa: bool = False
    # False makes the planner abstain.
    complete: bool = False
    # The loader partitions block_count + 1 slots even when it skips loading nextn weights.
    n_nextn_layers: int = 0
    attention_layers: Optional[tuple[bool, ...]] = None
    has_unplaced_tensors: bool = False
    # Looped GGUFs: physical layer of each KV cache slot; empty means one slot per row.
    cache_slot_rows: tuple[int, ...] = ()

    @property
    def n_cache_slots(self) -> int:
        return len(self.cache_slot_rows) or self.n_layers

    @property
    def spillable_bytes(self) -> int:
        return sum(b.spillable_bytes for b in self.blocks)

    @property
    def block_resident_bytes(self) -> int:
        return sum(b.resident_bytes for b in self.blocks)

    def kv_bytes(
        self,
        n_ctx: int,
        bytes_per_elem: int = 2,
    ) -> int:
        """bytes_per_elem: 2 = f16, 1 = about q8_0."""
        if self.kv_bytes_per_token_f16 <= 0 or n_ctx <= 0:
            return 0
        return self.kv_bytes_per_token_f16 * n_ctx * bytes_per_elem // 2


def _field(
    reader,
    key: str,
    default = None,
):
    f = reader.fields.get(key)
    if f is None:
        return default
    try:
        return f.contents()
    except Exception:
        return default


_SPLIT_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def split_shard_paths(path: str) -> Optional[list[str]]:
    directory, name = os.path.split(path)
    match = _SPLIT_SHARD_RE.match(name)
    if not match:
        return None
    prefix, _index, total = match.groups()
    return [
        os.path.join(directory, f"{prefix}-{i:05d}-of-{int(total):05d}.gguf")
        for i in range(1, int(total) + 1)
    ]


class _HeaderValue:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def contents(self):
        return self.value


class _HeaderTensor(NamedTuple):
    name: str
    n_bytes: int


class _HeaderReader:
    """The parts of gguf.GGUFReader that a layout needs, without numpy. Raises ValueError on a damaged or cut-off file."""

    def __init__(self, path: str):
        from utils.models.gguf_metadata import (
            iter_gguf_kv,
            iter_gguf_tensors,
            read_gguf_counts,
            read_gguf_string,
        )
        from utils.native_parts import gguf_constants

        sizes = gguf_constants().GGML_QUANT_SIZES
        self.fields: dict[str, _HeaderValue] = {}
        self.tensors: list[_HeaderTensor] = []
        names = set()
        with open(path, "rb") as f:
            n_tensors, n_kv = read_gguf_counts(f)
            alignment = 32
            for key, vtype in iter_gguf_kv(f, n_kv):
                if vtype == 8:
                    self.fields[key] = _HeaderValue(
                        read_gguf_string(f, 1 << 30).decode("utf-8", "replace")
                    )
                elif vtype == 9:
                    at = f.tell()
                    itype, count = struct.unpack("<IQ", f.read(12))
                    code = _SCALAR_CODES.get(itype)
                    if code is None or count > _MAX_LAYERS:
                        # A vocabulary or a chat list: iter_gguf_kv skips it.
                        f.seek(at)
                        continue
                    fmt = f"<{count}{code}"
                    self.fields[key] = _HeaderValue(
                        list(struct.unpack(fmt, f.read(struct.calcsize(fmt))))
                    )
                elif vtype in _SCALAR_CODES:
                    fmt = "<" + _SCALAR_CODES[vtype]
                    value = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                    self.fields[key] = _HeaderValue(value)
                    if key == "general.alignment":
                        alignment = max(1, int(value))
            end = 0
            for (raw, dims, ggml_type), offset in _with_offsets(f, iter_gguf_tensors(f, n_tensors)):
                block, size = sizes[ggml_type]
                n_bytes = math.prod(dims) * size // block
                name = raw.decode("utf-8", "replace")
                if name in names:
                    raise ValueError(f"tensor {name} is there twice")
                names.add(name)
                self.tensors.append(_HeaderTensor(name, n_bytes))
                end = max(end, offset + n_bytes)
            data = -(-f.tell() // alignment) * alignment
        if self.tensors and data + end > os.path.getsize(path):
            raise ValueError("GGUF tensor data is cut off")


def _with_offsets(f, tensors):
    for tensor in tensors:
        # The offset is the last field of the entry that was just read.
        f.seek(-8, 1)
        yield tensor, struct.unpack("<Q", f.read(8))[0]


def layout_from_gguf(
    path: str,
    *,
    all_shards: bool = False,
    files: Optional[Sequence[str]] = None,
) -> ModelLayout:
    """Never raises; may return an incomplete layout. all_shards needs every shard; files (path first) names the set."""
    try:
        readers = [_HeaderReader(path)]
        if all_shards and files:
            return _layout_from_readers(
                readers + [_HeaderReader(p) for p in files[1:]], complete = True
            )
        if all_shards and int(_field(readers[0], "split.count") or 0) > 1:
            shards = split_shard_paths(path)
            if not shards or not all(os.path.isfile(p) for p in shards):
                logger.debug("offload layout: split %s is missing a shard", path)
                return ModelLayout()
            readers = [_HeaderReader(p) for p in shards]
    except Exception as exc:
        logger.debug("offload layout: cannot read %s (%s)", path, exc)
        return ModelLayout()

    try:
        return _layout_from_readers(readers)
    except Exception as exc:
        logger.debug("offload layout: cannot interpret %s (%s)", path, exc)
        return ModelLayout()


def _loop_slot_rows(reader, arch: str, n_blocks: int) -> Optional[tuple[int, tuple[int, ...]]]:
    """(physical layers, physical layer of each KV slot) for a looped GGUF, else None; -ngl counts physical layers."""
    visit_indexed = _field(reader, f"{arch}.loop.start") is None
    prefix = f"{arch}.loop.core_" if visit_indexed else f"{arch}.loop."
    start = _field(reader, f"{prefix}start")
    end = _field(reader, f"{prefix}end")
    count = _field(reader, f"{arch}.num_loops" if visit_indexed else f"{arch}.loop.count")
    try:
        start, end, count = int(start), int(end), int(count)
    except (TypeError, ValueError):
        return None
    if count <= 1 or not 0 <= start < end:
        return None
    span = end - start
    repeats = (count - 1) * span
    n_phys = n_blocks - repeats if visit_indexed else n_blocks
    if end > n_phys:
        return None
    if visit_indexed:
        rows = (
            list(range(end)) + [start + k % span for k in range(repeats)] + list(range(end, n_phys))
        )
    else:
        rows = list(range(n_phys)) + [start + k % span for k in range(repeats)]
    return n_phys, tuple(rows)


def _layout_from_reader(reader) -> ModelLayout:
    return _layout_from_readers([reader])


def _layout_from_readers(readers, *, complete: bool = False) -> ModelLayout:
    """complete vouches that readers cover every file llama-server reads, whatever split.count says."""
    reader = readers[0]
    # Later files win: a --ple table overrides the one inside a single-file quant.
    tensors = list({str(t.name): t for r in readers for t in r.tensors}.values())
    # A partial split undercounts and can OOM under --fit off, so abstain.
    if not complete and (int(_field(reader, "split.count") or 0) or 1) != len(readers):
        return ModelLayout()

    arch = str(_field(reader, "general.architecture") or "")
    if not arch:
        return ModelLayout()

    blocks_total = _field(reader, f"{arch}.block_count")
    if not blocks_total:
        return ModelLayout()
    blocks_total = int(blocks_total)

    nextn = int(_field(reader, f"{arch}.nextn_predict_layers") or 0)
    n_layers = max(0, blocks_total - nextn)
    loop = _loop_slot_rows(reader, arch, n_layers)

    # Only 1 in full_attention_interval layers carries a KV cache; absent or 0 means all do.
    fai = int(_field(reader, f"{arch}.full_attention_interval") or 0)
    n_attention = -(-n_layers // fai) if fai > 0 else n_layers
    n_recurrent = max(0, n_layers - n_attention)

    n_kv_head = _field(reader, f"{arch}.attention.head_count_kv")
    n_head = _field(reader, f"{arch}.attention.head_count")
    n_embd = _field(reader, f"{arch}.embedding_length")
    key_len = _field(reader, f"{arch}.attention.key_length")
    val_len = _field(reader, f"{arch}.attention.value_length")
    if key_len is None and n_embd and n_head:
        key_len = int(n_embd) // int(n_head)
    if val_len is None:
        val_len = key_len
    if not n_kv_head or not key_len or not val_len:
        return ModelLayout()

    nemotron_h = arch in _NEMOTRON_H_ARCHS
    if nemotron_h and isinstance(n_kv_head, (list, tuple)):
        heads = [int(h) for h in list(n_kv_head)[:n_layers]]
        ffn = _field(reader, f"{arch}.feed_forward_length")
        ffn = (
            [int(f) for f in list(ffn)[:n_layers]]
            if isinstance(ffn, (list, tuple))
            else [0] * len(heads)
        )
        n_attention = sum(1 for h in heads if h > 0)
        n_recurrent = sum(1 for h, f in zip(heads, ffn) if h == 0 and f == 0)
        kv_per_token = sum(heads) * (int(key_len) + int(val_len)) * 2
    elif loop is not None:
        n_rows, slot_rows = loop
        if isinstance(n_kv_head, (list, tuple)):
            heads = [int(h) for h in n_kv_head]
            if len(heads) == n_rows:
                heads = [heads[r] for r in slot_rows]
            if len(heads) != len(slot_rows):
                return ModelLayout()
        else:
            heads = [int(n_kv_head)] * len(slot_rows)
        n_layers = n_rows
        n_attention = len(slot_rows)
        kv_per_token = sum(heads) * (int(key_len) + int(val_len)) * 2
    else:
        kv_per_token = int(n_attention) * int(n_kv_head) * (int(key_len) + int(val_len)) * 2

    has_swa = bool(_field(reader, f"{arch}.attention.sliding_window") or 0)

    d_inner = int(_field(reader, f"{arch}.ssm.inner_size") or 0)
    d_state = int(_field(reader, f"{arch}.ssm.state_size") or 0)
    n_group = int(_field(reader, f"{arch}.ssm.group_count") or 0)
    d_conv = int(_field(reader, f"{arch}.ssm.conv_kernel") or 0)
    recurrent = 0
    if n_recurrent and d_inner and d_state and d_conv:
        n_embd_r = max(0, d_conv - 1) * (d_inner + 2 * n_group * d_state)
        n_embd_s = d_state * d_inner
        recurrent = n_recurrent * (n_embd_r + n_embd_s) * 4

    n_expert = int(_field(reader, f"{arch}.expert_count") or 0)
    n_expert_used = _field(reader, f"{arch}.expert_used_count") or 0
    if nemotron_h and isinstance(n_expert_used, (list, tuple)):
        n_expert_used = max((int(n) for n in n_expert_used), default = 0)
    n_expert_used = int(n_expert_used)
    is_moe = bool(n_expert)

    spill: dict[int, int] = {}
    resident: dict[int, int] = {}
    lm_head = 0
    token_embd = 0
    per_layer_embd = 0
    other_resident = 0
    attention_blocks = set()
    recurrent_blocks = set()
    has_unplaced_tensors = False

    for tensor in tensors:
        name = str(tensor.name)
        nbytes = int(tensor.n_bytes)
        match = _BLOCK_RE.match(name)
        if match:
            index = int(match.group(1))
            tail = match.group(2)
            if arch in _QWEN_HYBRID_ARCHS and index < n_layers:
                if tail == "attn_q.weight":
                    attention_blocks.add(index)
                if tail == "ssm_a":
                    recurrent_blocks.add(index)
            spillable = _MOE_EXPERT_RE.match(tail) or (not is_moe and _DENSE_FFN_RE.match(tail))
            if spillable:
                spill[index] = spill.get(index, 0) + nbytes
            else:
                resident[index] = resident.get(index, 0) + nbytes
            continue
        if name not in {
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "output.bias",
            "output_norm.bias",
            "rope_freqs.weight",
        }:
            has_unplaced_tensors = True
        # Must precede the token_embd substring check, which would swallow the per-layer table.
        if is_per_layer_embedding(name):
            per_layer_embd += nbytes
        # token_embd_norm is a repeating-layer tensor, not a host-pinned input embedding.
        elif "token_embd" in name and not name.startswith("token_embd_norm"):
            token_embd += nbytes
        elif name == "output.weight":
            lm_head += nbytes
        else:
            other_resident += nbytes

    if not token_embd or (nextn and arch not in _QWEN_HYBRID_ARCHS):
        has_unplaced_tensors = True
    if not spill and not resident:
        return ModelLayout()

    # Tied embeddings: llama.cpp allocates a second full matrix on the output device.
    if not lm_head and token_embd:
        other_resident += token_embd

    all_block_indices = set(spill) | set(resident)
    block_indices = sorted(i for i in all_block_indices if i < n_layers)
    has_excluded = any(i >= n_layers for i in all_block_indices)
    excluded_bytes = sum(
        spill.get(i, 0) + resident.get(i, 0) for i in all_block_indices if i >= n_layers
    )
    blocks = tuple(
        BlockLayout(
            index = i,
            spillable_bytes = spill.get(i, 0),
            resident_bytes = resident.get(i, 0),
        )
        for i in block_indices
    )

    attention_layers = None
    if (
        len(blocks) == n_layers
        and not has_swa
        and not _field(reader, f"{arch}.attention.shared_kv_layers")
    ):
        if arch in _UNIFORM_KV_ARCHS and n_attention == n_layers:
            attention_layers = (True,) * n_layers
        elif (
            arch in _QWEN_HYBRID_ARCHS
            and n_group > 0
            and recurrent > 0
            and len(attention_blocks) == n_attention
            and len(recurrent_blocks) == n_recurrent
            and attention_blocks.isdisjoint(recurrent_blocks)
        ):
            attention_layers = tuple(i in attention_blocks for i in range(n_layers))

    return ModelLayout(
        arch = arch,
        n_layers = n_layers,
        n_attention_layers = int(n_attention),
        has_swa = has_swa,
        blocks = blocks,
        lm_head_bytes = lm_head,
        token_embd_bytes = token_embd,
        per_layer_embd_bytes = per_layer_embd,
        tensor_bytes = sum(int(t.n_bytes) for t in tensors),
        other_resident_bytes = other_resident,
        kv_bytes_per_token_f16 = kv_per_token,
        recurrent_bytes = recurrent,
        n_ctx_train = int(_field(reader, f"{arch}.context_length") or 0),
        is_moe = is_moe,
        n_expert = n_expert,
        n_expert_used = n_expert_used,
        has_excluded_blocks = has_excluded,
        excluded_block_bytes = excluded_bytes,
        n_nextn_layers = nextn,
        attention_layers = attention_layers,
        has_unplaced_tensors = has_unplaced_tensors
        or any(i >= blocks_total for i in all_block_indices),
        complete = True,
        cache_slot_rows = loop[1] if loop is not None else (),
    )


def spill_pattern_for(layout: ModelLayout, indices: Optional[list[int]] = None) -> str:
    """Anchored: llama.cpp uses regex_search, so an unanchored pattern also moves attention tensors."""
    # Must match _MOE_EXPERT_RE, or the plan credits bytes the pattern never moves
    body = "ffn_(up|gate|down|gate_up)_(exps|chexps)" if layout.is_moe else "ffn_(up|gate|down)"
    if indices is None:
        block = r"\d+"
    else:
        block = "|".join(str(i) for i in sorted(indices))
        block = f"({block})"
    return rf"^blk\.{block}\.{body}\.weight$"


LM_HEAD_PATTERN = r"^output\.weight$"


_INPUT_LAYER_TENSORS = frozenset(
    {
        "token_embd",
        "position_embd",
        "token_types",
        "value_embd",
        "per_layer_token_embd",
        "masked_embd_centroids",
        "masked_embd_ordering",
        "mask_embd",
    }
)
_HEADLESS_ARCHS = frozenset(
    {
        "bert",
        "nomic-bert",
        "nomic-bert-moe",
        "jina-bert-v2",
        "jina-bert-v3",
        "neo-bert",
        "modern-bert",
        "eurobert",
    }
)
# Copies of common.h LLM_FFN_EXPS_REGEX / LLM_FFN_DENSE_REGEX.
FFN_EXPS_OVERRIDE = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"
FFN_DENSE_OVERRIDE = r"\.ffn_(up|down|gate)\."
_CACHED_EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(gate_up|gate|up|down)_exps\.weight$")
_POSIX_CLASSES = {
    "alnum": "a-zA-Z0-9",
    "alpha": "a-zA-Z",
    "blank": r" \t",
    "cntrl": r"\x00-\x1f\x7f",
    "digit": "0-9",
    "d": "0-9",
    "graph": r"\x21-\x7e",
    "lower": "a-z",
    "print": r"\x20-\x7e",
    "punct": r"!-/:-@\[-`{-~",
    "space": r"\s",
    "s": r"\s",
    "upper": "A-Z",
    "w": r"\w",
    "xdigit": "0-9A-Fa-f",
}
_POSIX_CLASS_RE = re.compile(r"\[:([a-z]+):\]")


# llama-hparams.h LLAMA_MAX_LAYERS
_MAX_BLOCKS = 512


def block_ffn_overrides(count: int, body: str) -> list[str]:
    return [rf"blk\.{i}{body}" for i in range(min(max(0, int(count)), _MAX_BLOCKS))]


def std_regex(pattern: str) -> Optional[re.Pattern]:
    def posix(match: re.Match) -> str:
        cls = _POSIX_CLASSES.get(match.group(1))
        if cls is None:
            raise re.error(f"unknown class [:{match.group(1)}:]")
        return cls

    try:
        return re.compile(_POSIX_CLASS_RE.sub(posix, pattern))
    except re.error:
        return None


@dataclass(frozen = True)
class WeightPlacement:
    device_bytes: int
    host_bytes: int
    # Largest block's host weights: op offload copies them into the compute buffer.
    host_staging_bytes: int
    resolved: bool
    duplicate_bytes: int = 0
    host_expert_bytes: int = 0
    host_head_bytes: int = 0


def place_weights(
    tensor_bytes: dict[str, int],
    gpu_layers: Optional[int],
    overrides: Sequence[tuple[str, bool]] = (),
    architecture: Optional[str] = None,
) -> Optional[WeightPlacement]:
    """First matching override wins, else layers offload from the back; None gpu_layers offloads all."""
    blocks: dict[str, int] = {}
    for name in tensor_bytes:
        match = _BLOCK_RE.match(name)
        if match:
            blocks[name] = int(match.group(1))
    if not blocks:
        return None
    rank = {index: r for r, index in enumerate(sorted(set(blocks.values())))}
    n_owners = len(rank)
    first_gpu = 0 if gpu_layers is None else max(n_owners + 1 - max(0, int(gpu_layers)), 0)
    output_on_gpu = first_gpu <= n_owners

    resolved = True
    compiled: list[tuple[re.Pattern, bool]] = []
    for pattern, on_host in overrides:
        regex = std_regex(pattern)
        if regex is not None:
            compiled.append((regex, on_host))
        else:
            resolved = False

    def on_host_by_override(name: str) -> Optional[bool]:
        for regex, on_host in compiled:
            if regex.search(name):
                return on_host
        return None

    device = host = duplicate = 0
    staged: dict[int, int] = {}
    head = 0
    experts: dict[int, list] = {}
    tied_head = "output.weight" not in tensor_bytes and architecture not in _HEADLESS_ARCHS
    for name, size in tensor_bytes.items():
        size = int(size)
        if is_per_layer_embedding(name):
            continue
        stem = name.split(".", 1)[0]
        override = on_host_by_override(name)
        if stem in _INPUT_LAYER_TENSORS:
            # GET_ROWS is never offloaded, so never staged.
            input_on_host = override is not False
            if input_on_host:
                host += size
            else:
                device += size
            if name == "token_embd.weight" and tied_head:
                head_on_host = override is True or (override is None and not output_on_gpu)
                if head_on_host and output_on_gpu:
                    head += size
                # load_tensors reuses token_embd within one buffer type.
                if head_on_host != input_on_host:
                    duplicate += size
                    if head_on_host:
                        host += size
                    else:
                        device += size
            continue
        layer_on_gpu = rank[blocks[name]] >= first_gpu if name in blocks else output_on_gpu
        on_device = override is False or (override is None and layer_on_gpu)
        if on_device:
            device += size
        else:
            host += size
            if name in blocks:
                staged[blocks[name]] = staged.get(blocks[name], 0) + size
            elif output_on_gpu:
                head += size
        if name in blocks and layer_on_gpu and _CACHED_EXPERT_RE.match(name):
            entry = experts.setdefault(blocks[name], [0, False])
            if on_device:
                entry[1] = True
            else:
                entry[0] += size
    return WeightPlacement(
        device_bytes = device,
        host_bytes = host,
        host_staging_bytes = max(staged.values(), default = 0),
        resolved = resolved,
        duplicate_bytes = duplicate,
        host_expert_bytes = sum(b for b, any_on_device in experts.values() if not any_on_device),
        host_head_bytes = head,
    )
