# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The files `llama-quantize` makes, byte for byte, with the blocks computed on the graphics card."""

import os
import re
import struct
import subprocess

import torch

from .gguf_requant import REQUANT_TYPES, quantize_rows
from .gguf_stream_merge import _tensor_nbytes, read_gguf_layout

__all__ = ["CARD_METHODS", "quantize_on_card", "card_quantize_device"]

CARD_QUANTIZE_ENV = "UNSLOTH_GGUF_QUANTIZE_ON_CARD"
# From about this many threads on, llama-quantize is as fast as a card.
_MANY_THREADS = 32
CARD_METHODS = (
    "q4_0", "q4_1", "q4_k", "q4_k_s", "q4_k_m", "q5_k", "q5_k_s", "q5_k_m", "q6_k", "q8_0",
)  # fmt: skip
_TYPE_IDS = {
    "f32": 0, "f16": 1, "q4_0": 2, "q4_1": 3, "q8_0": 8, "q4_k": 12, "q5_k": 13, "q6_k": 14, "bf16": 30,
}  # fmt: skip
_FLOATS = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
_LINE = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+- \[[^\]]*\], type =\s*(\S+), size = .*?(?:MiB \((\w+)\))?\s*$")
_SLICE_BYTES = 64 << 20


class _NotOnCard(Exception):
    pass


def card_quantize_device():
    """The card to quantize on, or None where llama-quantize is the better choice."""
    asked = os.environ.get(CARD_QUANTIZE_ENV, "").strip().lower()
    if asked in ("0", "false", "no", "off") or not torch.cuda.is_available():
        return None
    if not asked and (os.cpu_count() or 1) >= _MANY_THREADS:
        return None
    return torch.device("cuda", torch.cuda.current_device())


def _plan(quantizer, source, method):
    """[(tensor name, target type)] in the order of the output file, from llama-quantize itself."""
    run = subprocess.run(
        [quantizer, "--dry-run", source, method], capture_output = True, text = True, errors = "replace"
    )
    if run.returncode:
        raise _NotOnCard(f"llama-quantize --dry-run: {(run.stderr or run.stdout)[-300:]}")
    plan = []
    for line in (run.stdout + "\n" + run.stderr).splitlines():
        found = _LINE.match(line)
        if found:
            name, now, then = found.groups()
            kind = _TYPE_IDS.get((then or now).lower())
            if kind is None:
                raise _NotOnCard(f"{name} becomes {then or now}")
            plan.append((name, kind))
    return plan


def _keys_of(quantizer, layout, method, beside):
    """(version, number of keys, their bytes, all four dims written?) as llama-quantize puts them into its files.

    It gets the keys of the source with one small tensor, so new keys or another order need no change here."""
    name = b"token_embd.weight"
    head = layout["header"][: layout["tensor_info_start"]]
    head = head[:8] + struct.pack("<Q", 1) + head[16:]
    head += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 32, 2, 1, 0)
    head += bytes(-len(head) % layout["alignment"]) + bytes(32 * 2 * 2)
    small, made = (f"{beside}.keys{end}" for end in ("-in", "-out"))
    try:
        with open(small, "wb") as file:
            file.write(head)
        run = subprocess.run([quantizer, small, made, method], capture_output = True)
        if run.returncode:
            raise _NotOnCard("llama-quantize did not take the keys of the source")
        out = read_gguf_layout(made)
        with open(made, "rb") as file:
            file.seek(out["tensor_info_start"])
            table = file.read(12 + len(name))
        dims = struct.unpack("<I", table[-4:])[0]
        if [info["name"] for info in out["tensors"]] != [name.decode()] or dims not in (2, 4):
            raise _NotOnCard("llama-quantize writes its header in another way")
        return out["version"], len(out["kvs"]), out["header"][24 : out["tensor_info_start"]], dims == 4
    finally:
        for path in (small, made):
            if os.path.exists(path):
                os.unlink(path)


def _header(keys, plan, infos):
    version, n_keys, raw_keys, all_dims = keys
    table, offset, places = [], 0, []
    for name, kind in plan:
        dims = [int(dim) for dim in infos[name]["ne"]]
        if all_dims:
            dims += [1] * (4 - len(dims))
        raw = name.encode("utf-8")
        table.append(
            struct.pack("<Q", len(raw)) + raw + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
            + struct.pack("<IQ", kind, offset)
        )  # fmt: skip
        size = _tensor_nbytes(infos[name], kind)
        places.append((offset, size))
        offset += -(-size // 32) * 32
    head = b"GGUF" + struct.pack("<IQQ", version, len(plan), n_keys) + raw_keys + b"".join(table)
    return head + bytes(-len(head) % 32), places


def _same_as_the_cpu(device, kinds):
    """The rounding of the blocks depends on exact float32 math, which a new card or torch could change."""
    x = torch.randn(64, 1024, generator = torch.Generator().manual_seed(3407)) * 0.02
    x[0] = 0
    return all(
        torch.equal(quantize_rows(x.to(device), kind).cpu(), quantize_rows(x, kind)) for kind in kinds
    )


def _read(handle, info, start, count, cols):
    dtype = _FLOATS[info["type"]]
    rows = torch.empty((count, cols), dtype = dtype, pin_memory = torch.cuda.is_available())
    handle.seek(start)
    view = memoryview(rows.view(torch.uint8).numpy()).cast("B")
    if handle.readinto(view) != len(view):
        raise _NotOnCard("the 16-bit GGUF is shorter than its header says")
    return rows


def _write_all(source, layout, infos, files, plans, device):
    """One pass over the 16-bit file for all outputs."""
    with open(source, "rb", buffering = 0) as handle:
        for name, info in infos.items():
            jobs = {}
            for out, (places, data_start) in files.items():
                kind, (offset, size) = plans[out][name], places[name]
                jobs.setdefault(kind, []).append((out, data_start + offset))
            cols, count = int(info["ne"][0]), 1
            for dim in info["ne"][1:]:
                count *= int(dim)
            width = _tensor_nbytes(info) // count
            step = max(1, _SLICE_BYTES // width)
            begin = layout["data_start"] + info["offset"]
            for first in range(0, count, step):
                rows = _read(handle, info, begin + first * width, min(step, count - first), cols)
                if not torch.isfinite(rows).all():
                    raise _NotOnCard(f"{name} holds a value that is not finite")
                on_card = None
                for kind, targets in jobs.items():
                    if kind == info["type"]:
                        data = rows.view(torch.uint8)
                    else:
                        if on_card is None:
                            on_card = rows.to(device, non_blocking = True)
                        data = quantize_rows(on_card, kind).cpu()
                    raw = memoryview(data.contiguous().numpy()).cast("B")
                    row_bytes = len(raw) // rows.shape[0]
                    for out, at in targets:
                        out.seek(at + first * row_bytes)
                        out.write(raw)


def quantize_on_card(source, outputs, quantizer, device = None):
    """{method: path} written as llama-quantize would, or a sentence that says why not (then nothing is left behind)."""
    device = device or card_quantize_device()
    if device is None:
        return "no card, or enough processor threads"
    opened = {}
    done = False
    try:
        layout = read_gguf_layout(source)
        infos = {info["name"]: info for info in sorted(layout["tensors"], key = lambda info: info["offset"])}
        if any(info["type"] not in _FLOATS for info in infos.values()):
            return "the source is quantized"
        plans, headers, kinds = {}, {}, set()
        for method, path in outputs.items():
            if method not in CARD_METHODS:
                return f"{method} is not made on the card"
            plan = _plan(quantizer, source, method)
            if len(plan) != len(infos) or {name for name, _ in plan} != infos.keys():
                return "llama-quantize names other tensors"
            headers[method] = _header(_keys_of(quantizer, layout, method, path), plan, infos)
            plans[method] = dict(plan)
            kinds |= {
                kind for name, kind in plan
                if kind != infos[name]["type"] and REQUANT_TYPES[kind][2] is not None
            }  # fmt: skip
        if not _same_as_the_cpu(device, sorted(kinds)):
            return "this card rounds differently"
        files, wanted = {}, {}
        for method, path in outputs.items():
            head, places = headers[method]
            out = opened[path] = open(path, "wb", buffering = 0)
            out.write(head)
            out.truncate(len(head) + places[-1][0] + -(-places[-1][1] // 32) * 32)
            files[out] = (dict(zip(plans[method], places)), len(head))
            wanted[out] = plans[method]
        _write_all(source, layout, infos, files, wanted, device)
        done = True
        return None
    except Exception as error:
        return (str(error).splitlines() or [type(error).__name__])[0]
    finally:
        for path, out in opened.items():
            out.close()
            if not done and os.path.exists(path):
                os.unlink(path)
