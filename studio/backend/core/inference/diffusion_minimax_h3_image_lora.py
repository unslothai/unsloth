# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRAs of a MiniMax-H3-Image load from the hosted int8 file: they stay beside the int8 weights and are added to each
layer's output. Merging them would round weights that are int8 already a second time (LPIPS to bf16 0.139 against
0.076 for a LoRA merged before the first rounding). The strength of each LoRA can change between two pictures."""

from __future__ import annotations

from typing import Any, Optional, Sequence

_ATTR = "_unsloth_h3_side_loras"
_PROJECTIONS = ("to_q", "to_k", "to_v")
_WRITERS = ("to_out.0", "ff.net.2")
_CLASS: Any = None


def _side_lora_class() -> Any:
    global _CLASS
    if _CLASS is not None:
        return _CLASS
    import torch
    from torch import nn

    from .diffusion_int8_gemm import columns_linear
    from .diffusion_int8_lora_columns import installed

    class H3SideLora(nn.Module):
        """``base(x) + (x @ A) @ B``. ``A`` / ``B`` hold every LoRA of the layer; they are plain attributes, so a
        streamer moves only the int8 weights and these stay on the card."""

        _unsloth_side_lora = True

        def __init__(self, base: Any, dtype: Any) -> None:
            super().__init__()
            self.base = base
            self.__dict__.update(_dtype = dtype, _terms = None, _on = {})

        def set_terms(self, terms: Optional[tuple]) -> None:
            self.__dict__.update(_terms = terms, _on = {})

        @property
        def active(self) -> bool:
            return self._terms is not None

        def _factors(self, device: Any) -> tuple:
            found = self._on.get(device)
            if found is None:
                found = self._on[device] = tuple(
                    t.to(device = device, dtype = self._dtype) for t in self._terms
                )
            return found

        def add(self, x: Any, y: Any) -> Any:
            """The base layer's fresh output ``y`` for input ``x``, with the LoRAs added."""
            if self._terms is None:
                return y
            a, b = self._factors(y.device)
            u = x.reshape(-1, x.shape[-1]).to(a.dtype) @ a
            flat = y.reshape(-1, y.shape[-1])
            if flat.dtype != b.dtype:  # a float16 card: float32 factors, one rounding at the end
                return torch.addmm(flat.to(b.dtype), u, b).to(y.dtype).reshape(y.shape)
            if torch.is_grad_enabled():
                return torch.addmm(flat, u, b).reshape(y.shape)
            return flat.addmm_(u, b).reshape(y.shape)

        @property
        def columns(self) -> Any:
            """The LoRAs as part of the base layer's int8 multiply (``diffusion_int8_lora_columns``), or None."""
            return installed(self.base) if self._terms is not None else None

        def forward(self, x: Any) -> Any:
            plan = self.columns
            y = None if plan is None else columns_linear(self.base, x, plan)
            return self.add(x, self.base(x)) if y is None else y

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                if name == "base":
                    raise
                return getattr(self._modules["base"], name)

    _CLASS = H3SideLora
    return _CLASS


def split(module: Any) -> tuple:
    """``(the layer itself, its LoRAs or None)``."""
    if getattr(type(module), "_unsloth_side_lora", False):
        return module.base, module if module.active else None
    return module, None


class _Seat:
    """One layer that carries LoRAs: ``parts`` is ``[(LoRA index, A, B, scale, first output row), ...]``."""

    def __init__(self, parent: Any, leaf: str, path: str) -> None:
        self.parent, self.leaf, self.path, self.parts, self.layer = parent, leaf, path, [], None


def _seat_of(root: Any, module: str, seats: dict) -> tuple:
    """(seat, first output row, rows, columns) of a LoRA's module path; a fused ``to_qkv`` serves its three names."""
    parent_path, _, leaf = module.rpartition(".")
    first = 0
    try:
        parent = root.get_submodule(parent_path)
        if leaf in _PROJECTIONS and getattr(parent, "fused_projections", False):
            rows = int(parent.to_qkv.out_features) // 3
            first, leaf = rows * _PROJECTIONS.index(leaf), "to_qkv"
        else:
            rows = int(getattr(parent, leaf).out_features)
        columns = int(getattr(parent, leaf).in_features)
    except AttributeError:
        raise ValueError(f"LoRA layer {module} names no Linear of this model") from None
    path = f"{parent_path}.{leaf}"
    if path not in seats:
        seats[path] = _Seat(parent, leaf, path)
    return seats[path], first, rows, columns


def _output_scale(root: Any, seat: _Seat, linear: Any, b: Any) -> Any:
    """``b`` with the factors a float16 card's int8 layers fold into their outputs (``stream_runs_rescaled``)."""
    stream = root.__dict__.get("_unsloth_stream_scale")
    if not stream:
        return b
    linear = getattr(linear, "inner", linear)
    scale = getattr(linear, "_unsloth_out_scale", None)
    if (
        scale is None
        and seat.path.startswith("transformer_blocks.")
        and seat.path.endswith(_WRITERS)
    ):
        scale = 1.0 / float(stream)
    if scale is not None:
        b = b * float(scale)
    value = getattr(linear, "_unsloth_value_half_scale", None)
    if value is not None:
        b = b.clone()
        b[:, : b.shape[1] // 2] *= float(value)
    return b


class SideLoras:
    """The LoRAs of one transformer. ``weights`` are in the order of the load's selection."""

    def __init__(
        self,
        transformer: Any,
        loras: Sequence[dict],
        device: Any,
        resident: bool = False,
    ) -> None:
        from .diffusion_minimax_h3_image import FP16_CONTRACT_ATTR

        import torch

        self.root, self.device = transformer, torch.device(device)
        fp16 = bool(transformer.__dict__.get(FP16_CONTRACT_ATTR))
        self.dtype = torch.float32 if fp16 else torch.bfloat16
        self.fused = resident and not fp16
        self.weights: tuple = ()
        seats: dict = {}
        for index, deltas in enumerate(loras):
            for module, terms in deltas.items():
                seat, first, rows, columns = _seat_of(transformer, module, seats)
                for a, b, scale in terms:
                    if (b.shape[0], a.shape[1]) != (rows, columns):
                        raise ValueError(
                            f"LoRA for {module} is {(int(b.shape[0]), int(a.shape[1]))}, the layer is {(rows, columns)}"
                        )
                    seat.parts.append((index, a, b, float(scale), first))
        self.seats = list(seats.values())
        self.count = len(loras)
        for seat in self.seats:  # after every check: a refused file leaves the model as it was
            seat.layer = _side_lora_class()(getattr(seat.parent, seat.leaf), self.dtype)
            _put(seat.parent, seat.leaf, seat.layer)

    def set_weights(self, weights: Sequence[float]) -> None:
        import torch

        from .diffusion_int8_lora_columns import install

        weights = tuple(float(w) for w in weights)
        if len(weights) != self.count:
            raise ValueError(f"{len(weights)} LoRA weights for {self.count} LoRAs")
        ready = []
        for seat in self.seats:
            columns_a, rows_b = [], []
            width = int(seat.layer.base.out_features)
            for index, a, b, scale, first in seat.parts:
                if not weights[index]:
                    continue
                row = torch.zeros((b.shape[1], width), device = self.device, dtype = torch.float32)
                row[:, first : first + b.shape[0]] = (
                    b.to(self.device, torch.float32).T * scale * weights[index]
                )
                same = next((i for i, kept in enumerate(columns_a) if kept is a), None)
                if same is None:
                    # a fused q / k / v LoRA has one A for the three
                    same = next(
                        (
                            i
                            for i, kept in enumerate(columns_a)
                            if kept.shape == a.shape and torch.equal(kept, a)
                        ),
                        None,
                    )
                if same is None:
                    columns_a.append(a)
                    rows_b.append(row)
                else:
                    rows_b[same] += row
            if not columns_a:
                ready.append(None)
                continue
            left = torch.cat([a.to(self.device, torch.float32).T for a in columns_a], dim = 1)
            right = _output_scale(self.root, seat, seat.layer.base, torch.cat(rows_b))
            ready.append((left.to(self.dtype).contiguous(), right.to(self.dtype).contiguous()))
        self.columns = 0
        for seat, terms in zip(self.seats, ready):
            left, right = terms or (None, None)
            fused = self.fused and seat.path.startswith("transformer_blocks.")
            if fused and install(seat.layer.base, left, right):
                self.columns += 1
                terms = tuple(
                    t.cpu() for t in terms
                )  # only for a call the int8 multiply does not take
            seat.layer.set_terms(terms)
        self.weights = weights


def _put(parent: Any, leaf: str, module: Any) -> None:
    """``setattr`` for a child of a ModuleList too (``net.2``)."""
    parent._modules[leaf] = module


def attach(
    transformer: Any,
    loras: Sequence[dict],
    weights: Sequence[float],
    device: Any,
    resident: bool = False,
) -> SideLoras:
    """Puts each LoRA (``native_lora_deltas`` output, read at weight 1) beside the layers it trains; after the speed
    levers, which look for the bare int8 layers. ``resident``: no block ever leaves the card, so the LoRAs may share the
    int8 multiply of its layers."""
    side = SideLoras(transformer, loras, device, resident)
    side.set_weights(weights)
    transformer.__dict__[_ATTR] = side
    return side


def side_loras(transformer: Any) -> Optional[SideLoras]:
    return getattr(transformer, "__dict__", {}).get(_ATTR)
