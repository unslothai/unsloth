# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Shares a tensor parallel vLLM engine's weight shards with tp_native training.

The embedding stays a whole copy (tp_native replicates it; vLLM's is vocab parallel). An untied lm_head aliases
vLLM's rows under the vocab-parallel head (UNSLOTH_TP_VOCAB_PARALLEL=1) when vLLM pads no rows; else a copy.
"""

import os

__all__ = [
    "vllm_tensor_parallel_kwargs",
    "vllm_tp_fast_inference_problem",
    "prepare_vllm_tp_views",
    "adopt_vllm_tp_views",
    "has_vllm_tp_views",
]

_VLLM_TP = "_unsloth_vllm_tp"
ADOPTED_VIEWS = [0]


def _env_tp():
    from .tp_env import env_layout

    layout = env_layout()
    if layout is None or getattr(layout, "tp", 1) <= 1:
        return None
    return layout


def vllm_tp_fast_inference_problem(layout, values, four_bit):
    if getattr(layout, "pp", 1) > 1:
        return "pipeline parallel with vLLM (fast_inference)"
    if four_bit or values.get("load_in_8bit") or values.get("load_in_fp8"):
        return (
            "a quantized vLLM engine under tensor parallel (fast_inference shares 16-bit weights only at "
            "UNSLOTH_TP_SIZE > 1; set load_in_4bit = False)"
        )
    if values.get("full_finetuning"):
        return "full finetuning with vLLM under tensor parallel (LoRA only)"
    return None


def vllm_tensor_parallel_kwargs(allowed_args):
    layout = _env_tp()
    if layout is None:
        return {}
    if "tensor_parallel_size" not in allowed_args:
        raise NotImplementedError(
            "Unsloth: this unsloth_zoo has no tensor parallel vLLM engine (load_vllm(tensor_parallel_size)); "
            "upgrade unsloth_zoo, or set fast_inference = False."
        )
    return {"tensor_parallel_size": int(layout.tp)}


def has_vllm_tp_views(model):
    return any(getattr(p, _VLLM_TP, None) is not None for p in model.parameters())


def prepare_vllm_tp_views(model, tp_mesh):
    tp, ranks = tp_mesh.size(), tp_mesh.mesh.tolist()
    count = 0
    for name, p in model.named_parameters():
        layout = getattr(p, _VLLM_TP, None)
        if layout is None:
            continue
        dim, full, vtp, vranks = layout
        if vtp != tp or list(vranks) != ranks:
            raise ValueError(
                f"Unsloth: '{name}' is a view of a vLLM shard over ranks {list(vranks)} (tensor_parallel_size = "
                f"{vtp}), but the tensor parallel mesh is {ranks}; vLLM's tp groups must be the training tp mesh."
            )
        if tuple(p.shape) != tuple(s // tp if i == dim else s for i, s in enumerate(full)):
            raise ValueError(
                f"Unsloth: '{name}' holds {tuple(p.shape)}, not 1 / {tp} of {tuple(full)}."
            )
        p._unsloth_tp_full_shape = tuple(full)
        p._unsloth_tp_preload_ranks = ranks
        count += 1
    return count


def adopt_vllm_tp_views(
    model,
    tp_plan,
    tp_mesh,
    vocab_head = None,
):
    from .tp_native import _PRELOADED, COLWISE, ROWWISE, _weight

    tp = tp_mesh.size()
    adopted = set()
    if vocab_head is not None:
        # The vocab-parallel lm_head shards rows [r * V / tp, (r + 1) * V / tp), as vLLM's unpadded ParallelLMHead.
        weight, _ = _weight(vocab_head)
        layout = getattr(weight, _VLLM_TP, None)
        if layout is not None:
            if layout[0] != 0:
                raise ValueError(
                    f"Unsloth: lm_head is vLLM's Shard({layout[0]}) view, not its vocab rows; it cannot alias vLLM's shard."
                )
            setattr(weight, _PRELOADED, ("vocab", (layout[1][0],), tp))
            adopted.add(id(weight))
    for region in tp_plan.regions:
        for proj in region.projs:
            path = f"{region.path}.{proj.name}"
            weight, base = _weight(proj.module)
            layout = getattr(weight, _VLLM_TP, None)
            if layout is None:
                continue
            want = {COLWISE: 0, ROWWISE: 1}.get(proj.style)
            if want != layout[0] or len(proj.parts) != 1:
                raise ValueError(
                    f"Unsloth: '{path}' is vLLM's Shard({layout[0]}) view, but the tensor parallel plan shards it "
                    f"as {proj.style} with parts {tuple(proj.parts)}; it cannot alias vLLM's shard."
                )
            for t in (weight, base.bias):
                if t is None or getattr(t, _VLLM_TP, None) is None:
                    continue
                setattr(t, _PRELOADED, (proj.style, tuple(proj.parts), tp))
                adopted.add(id(t))
    stray = [
        n
        for n, p in model.named_parameters()
        if getattr(p, _VLLM_TP, None) is not None and id(p) not in adopted
    ]
    if stray:
        raise ValueError(
            f"Unsloth: {stray[:3]} are views of vLLM tensor parallel shards that this tensor parallel plan does not "
            "shard; the model cannot share vLLM's weights (a vLLM lm_head shard needs the vocab-parallel head: "
            "UNSLOTH_TP_VOCAB_PARALLEL=1)."
        )
    ADOPTED_VIEWS[0] += len(adopted)
    if os.environ.get("UNSLOTH_VLLM_TP_DEBUG", "0") == "1":
        print(f"Unsloth: tensor parallel training aliases {len(adopted)} vLLM shard views.")
    return len(adopted)
