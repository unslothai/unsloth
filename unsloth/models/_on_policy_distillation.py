# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""On-policy distillation helpers (Thinking Machines, "On-Policy Distillation"; tinker-cookbook
``distillation/train_on_policy.py``).

- ``teacher_model = "base"`` for GKDTrainer / DistillationTrainer: a LoRA student's own base weights, scored with the
  adapter disabled, are the teacher. No second copy of the weights is loaded.
- GRPO ``unsloth_distillation_coef``: adds ``A_t = -coef * (log q(x_t) - log p_teacher(x_t))`` (no discount) to the
  environment advantages, where ``q`` is the sampler that drew the tokens. The teacher is the adapter-off base
  (``unsloth_distillation_teacher = "base"``) or a model passed as ``GRPOTrainer(..., teacher_model = ...)``.
  Opt-in ``unsloth_distillation_terminal_tokens`` (e.g. ``"<|im_end|>,<|endoftext|>"``): a sampled token in that set is
  scored as the set's summed probability under both student and teacher, so a teacher that ends turns with another
  stop token (an adapter-off Base under a chat template) does not penalise the student's stop.
- AsyncGRPO ``unsloth_sampler_kl_coef``: Tinker's StableReinforce KL to the sampler, ``coef * sum_t k(q, p)``."""

import contextlib
import functools
import os
import sys

import torch

__all__ = [
    "ADAPTER_OFF_TEACHER",
    "AdapterOffTeacher",
    "is_adapter_off_teacher",
    "resolve_teacher_model",
    "check_teacher_tokenizer",
    "on_policy_distillation_advantages",
    "score_completion_logps",
    "forwards_are_collective",
    "grpo_setup_distillation",
    "grpo_check_sampler_kl",
    "grpo_add_distillation_advantages",
    "wrap_grpo_on_policy_distillation",
    "sampler_kl_per_token",
]

ADAPTER_OFF_TEACHER = "base"


def is_adapter_off_teacher(teacher_model):
    """True for the ``teacher_model = "base"`` request (a local folder named base is ``"./base"``)."""
    return isinstance(teacher_model, str) and teacher_model.strip().lower() == ADAPTER_OFF_TEACHER


def _unwrap(model):
    seen = 0
    while seen < 8 and model is not None:
        inner = getattr(model, "module", None)
        if isinstance(model, torch.nn.parallel.DistributedDataParallel) and inner is not None:
            model = inner
        elif getattr(model, "_orig_mod", None) is not None:
            model = model._orig_mod
        else:
            break
        seen += 1
    return model


def _peft_student(model, who):
    student = _unwrap(model)
    if (
        student is None
        or not callable(getattr(student, "disable_adapter", None))
        or not hasattr(student, "peft_config")
    ):
        raise ValueError(
            f"Unsloth: {who} uses the base model with the adapter disabled as the teacher, which needs a LoRA "
            "student. Call FastLanguageModel.get_peft_model first, or pass a separate teacher model."
        )
    return student


@contextlib.contextmanager
def _adapter_off(student):
    # Nested disable_adapter() would re-enable the adapter on the inner exit: only disable once.
    if getattr(student, "_unsloth_adapter_off_depth", 0) > 0:
        yield
        return
    student._unsloth_adapter_off_depth = 1
    try:
        with student.disable_adapter():
            yield
    finally:
        student._unsloth_adapter_off_depth = 0


@contextlib.contextmanager
def _dropout_off(dropouts):
    # Dropout only: the model's training flag also picks Unsloth's padding-free and checkpointing paths.
    live = [m for m in dropouts if m.training]
    for m in live:
        m.training = False
    try:
        yield
    finally:
        for m in live:
            m.training = True


def _base_module(module):
    original = getattr(module, "original_module", None)
    return original if isinstance(original, torch.nn.Module) else module


class AdapterOffTeacher(torch.nn.Module):
    """A LoRA student with its adapter disabled, standing in for a frozen teacher.

    It owns no parameters or submodules, so accelerate's ``prepare_model``, ``.eval()`` and ``.to()`` leave the student
    alone; attribute reads (``config``, ``base_model``, ``get_output_embeddings``, ...) go to the student's causal LM,
    the object TRL reaches through a PEFT model."""

    _unsloth_adapter_off_teacher = True

    def __init__(self, student):
        super().__init__()
        peft = _peft_student(student, 'teacher_model = "base"')
        inner = getattr(getattr(peft, "base_model", None), "model", None) or peft
        object.__setattr__(self, "_unsloth_student", peft)
        object.__setattr__(self, "_unsloth_adapter_off_student_model", inner)

    def _dropouts(self):
        cached = self.__dict__.get("_unsloth_dropouts")
        if cached is None:
            cached = tuple(
                m
                for name, m in self._unsloth_student.named_modules()
                if isinstance(m, torch.nn.modules.dropout._DropoutNd)
                and m.p > 0
                and ".lora_dropout." not in f".{name}."
            )
            object.__setattr__(self, "_unsloth_dropouts", cached)
        return cached

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = self.__dict__.get("_unsloth_adapter_off_student_model", None)
            if inner is None:
                raise
            return getattr(inner, name)

    def __call__(self, *args, **kwargs):
        with (
            torch.no_grad(),
            _adapter_off(self._unsloth_student),
            _dropout_off(self._dropouts()),
        ):
            return super().__call__(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return self._unsloth_student(*args, **kwargs)

    def get_output_embeddings(self):
        # A head trained through modules_to_save is a ModulesToSaveWrapper whose weight is the adapter's copy outside
        # this context; callers that project hidden states themselves (DistillationTrainer) need the base head.
        return _base_module(self._unsloth_adapter_off_student_model.get_output_embeddings())

    def get_input_embeddings(self):
        return _base_module(self._unsloth_adapter_off_student_model.get_input_embeddings())

    def generate(self, *args, **kwargs):
        # GKD seq_kd samples targets from the teacher: the base model's, so with the adapter off as well.
        with (
            torch.no_grad(),
            _adapter_off(self._unsloth_student),
            _dropout_off(self._dropouts()),
        ):
            return self._unsloth_student.generate(*args, **kwargs)

    def __repr__(self):
        return f"AdapterOffTeacher({type(self._unsloth_adapter_off_student_model).__name__}, adapter disabled)"


def _native_parallel_modes(model):
    """Unsloth's environment-driven native sharding of ``model`` (never reflected in ``args.fsdp``)."""
    checks = (
        ("pipeline parallel", "pp_native", "is_pipeline_parallel"),
        ("FSDP2", "fsdp2_native", "is_native_fsdp2"),
        ("tensor parallel", "tp_native", "is_tensor_parallel"),
        ("expert parallel", "ep_native", "is_expert_parallel"),
    )
    modes = []
    for name, module, check in checks:
        # A mode whose module was never imported has not sharded anything.
        fn = getattr(sys.modules.get(f"unsloth.models.{module}", None), check, None)
        try:
            if callable(fn) and fn(model):
                modes.append(name)
        except Exception:
            pass
    return modes


def resolve_teacher_model(
    teacher_model,
    model,
    args = None,
    who = "GKDTrainer",
    sharded_forward_ok = False,
):
    """``"base"`` becomes the adapter-off view of ``model`` (also inside a DistillationTrainer teacher mapping);
    anything else is returned unchanged.

    ``sharded_forward_ok``: the caller only runs whole forwards of the teacher, the same number on every rank (GRPO's
    scoring), so Unsloth's native FSDP2 / tensor / expert parallel student can serve as the teacher. TRL's GKD and
    DistillationTrainer also call it on their own (generation, projecting hidden states through the head), which
    sharded weights do not support."""
    if isinstance(teacher_model, dict):
        if not any(is_adapter_off_teacher(t) for t in teacher_model.values()):
            return teacher_model
        return {
            k: resolve_teacher_model(t, model, args, who, sharded_forward_ok)
            for k, t in teacher_model.items()
        }
    if not is_adapter_off_teacher(teacher_model):
        return teacher_model
    if args is not None and (getattr(args, "deepspeed", None) or getattr(args, "fsdp", None)):
        raise ValueError(
            f'Unsloth: {who}(teacher_model = "base") scores the student\'s own weights with the adapter off, which '
            "DeepSpeed and FSDP shard. Use DDP or one GPU, or pass a separate teacher model."
        )
    if model is None or isinstance(model, str):
        raise ValueError(
            f'Unsloth: {who}(teacher_model = "base") needs the loaded LoRA student as model.'
        )
    modes = _native_parallel_modes(model)
    # A pipeline stage holds only its own layers: a plain forward of it is not the model.
    refused = [m for m in modes if not sharded_forward_ok or m == "pipeline parallel"]
    if refused:
        raise ValueError(
            f'Unsloth: {who}(teacher_model = "base") scores the student\'s own weights with the adapter off, but '
            f"they are sharded by {' and '.join(refused)}. Use DDP or one GPU, or pass a separate teacher model."
        )
    return AdapterOffTeacher(model)


_SKIP_TOKENIZER_CHECK = "UNSLOTH_DISTILLATION_SKIP_TOKENIZER_CHECK"


def _text_tokenizer(processing_class):
    """A processor's text tokenizer, or the tokenizer itself."""
    inner = getattr(processing_class, "tokenizer", None)
    if inner is not None and callable(getattr(inner, "get_vocab", None)):
        return inner
    return processing_class


def _teacher_tokenizer_source(teacher):
    """The hub id / folder a teacher was loaded from (``config._name_or_path``), or None."""
    if isinstance(teacher, str):
        return teacher or None
    teacher = _unwrap(teacher)
    config = getattr(teacher, "config", None)
    if config is None:
        config = getattr(
            getattr(getattr(teacher, "base_model", None), "model", None), "config", None
        )
    source = getattr(config, "_name_or_path", None) or getattr(config, "name_or_path", None)
    return source if isinstance(source, str) and source else None


def _added_tokens(tokenizer):
    try:
        return {
            int(i): str(getattr(t, "content", t)) for i, t in tokenizer.added_tokens_decoder.items()
        }
    except Exception:
        return {}


def _token_diffs(
    student,
    teacher,
    ignore = (),
):
    """Sorted ``(id, student token, teacher token)`` for every id the two mappings disagree on."""
    s_by_id = {i: t for t, i in student.items() if t not in ignore}
    t_by_id = {i: t for t, i in teacher.items()}
    return [
        (i, s_by_id.get(i), t_by_id.get(i))
        for i in sorted(set(s_by_id) | set(t_by_id))
        if s_by_id.get(i) != t_by_id.get(i)
    ]


def tokenizer_mismatches(student_tokenizer, teacher_tokenizer):
    """``(errors, warnings)`` comparing token -> id maps, added tokens and the bos / eos / pad ids.

    Errors: any token mapped to a different id (``get_vocab()`` includes added tokens), so the teacher's log-prob of
    an id is about another string. A token only the student has that is its own pad token is ignored (Unsloth may add
    one). Warnings: added-token registrations or bos / eos / pad ids that differ over the same vocabulary (a Base student of an Instruct teacher ends
    turns with another token); the scored ids still mean the same strings."""
    student = _text_tokenizer(student_tokenizer)
    teacher = _text_tokenizer(teacher_tokenizer)
    errors, notes = [], []
    pad = getattr(student, "pad_token", None)
    ignore = (pad,) if isinstance(pad, str) and pad not in teacher.get_vocab() else ()
    diffs = _token_diffs(student.get_vocab(), teacher.get_vocab(), ignore)
    if diffs:
        shown = ", ".join(f"id {i}: student {s!r} vs teacher {t!r}" for i, s, t in diffs[:5])
        more = f" (+{len(diffs) - 5} more)" if len(diffs) > 5 else ""
        errors.append(f"{len(diffs)} token ids map to different tokens: {shown}{more}")
    s_added, t_added = _added_tokens(student), _added_tokens(teacher)
    added = sorted(
        i
        for i in set(s_added) | set(t_added)
        if s_added.get(i) != t_added.get(i) and s_added.get(i) not in ignore
    )
    if added and not diffs:
        # Same token -> id map, only the added / special registration differs: the scored ids mean the same strings.
        shown = ", ".join(
            f"id {i}: student {s_added.get(i)!r} vs teacher {t_added.get(i)!r}" for i in added[:5]
        )
        notes.append(f"added token registrations differ: {shown}")
    for role in ("bos", "eos", "pad"):
        s_id = getattr(student, f"{role}_token_id", None)
        t_id = getattr(teacher, f"{role}_token_id", None)
        if s_id is not None and t_id is not None and s_id != t_id:
            notes.append(f"{role}_token_id student {s_id} vs teacher {t_id}")
    return errors, notes


def check_teacher_tokenizer(
    teacher,
    student_tokenizer,
    who = "GRPOTrainer",
):
    """Refuse a separate teacher whose tokenizer maps ids to other tokens than the student's.

    A vocab_size check alone passes Qwen2.5 vs Qwen3 (both 151936 rows; Qwen3 adds <think> / </think> and tool
    tokens). Loads only the teacher's tokenizer files, from the folder / hub id its config was loaded from; when that
    cannot be read the check is skipped with a warning. ``UNSLOTH_DISTILLATION_SKIP_TOKENIZER_CHECK=1`` skips it."""
    if isinstance(teacher, dict):
        for value in teacher.values():
            check_teacher_tokenizer(value, student_tokenizer, who)
        return
    if teacher is None or isinstance(teacher, AdapterOffTeacher) or student_tokenizer is None:
        return
    if os.environ.get(_SKIP_TOKENIZER_CHECK, "0").strip().lower() in ("1", "true", "yes", "on"):
        return
    student = _text_tokenizer(student_tokenizer)
    if not callable(getattr(student, "get_vocab", None)):
        return
    source = _teacher_tokenizer_source(teacher)
    if source is None or source == getattr(student, "name_or_path", None):
        return
    import warnings

    try:
        from transformers import AutoTokenizer
        teacher_tokenizer = AutoTokenizer.from_pretrained(source)
    except Exception as error:
        warnings.warn(
            f"Unsloth: {who} could not load the teacher's tokenizer from {source!r} ({type(error).__name__}), so only "
            "vocab_size was checked. Token ids must mean the same tokens to the student and the teacher.",
            stacklevel = 2,
        )
        return
    errors, notes = tokenizer_mismatches(student, teacher_tokenizer)
    if errors:
        raise ValueError(
            f"Unsloth: {who} distillation needs the teacher to share the student's tokenizer, but the teacher "
            f"tokenizer from {source!r} differs: {'; '.join(errors)}. The teacher's log-probs would score other "
            "tokens than the student sampled. Use a teacher from the same tokenizer family, or set "
            f"{_SKIP_TOKENIZER_CHECK}=1 to skip this check."
        )
    if notes:
        warnings.warn(
            f"Unsloth: {who} teacher tokenizer from {source!r} shares the student's vocabulary but its special "
            f"tokens differ ({'; '.join(notes)}).",
            stacklevel = 2,
        )


def on_policy_distillation_advantages(
    student_logps,
    teacher_logps,
    mask,
    coef = 1.0,
):
    """Tinker incorporate_kl_penalty with kl_discount_factor = 0: ``-coef * mask * (log q - log p_teacher)``.

    float32, zero off the mask, and zero where either log-prob is not finite (an unscored vLLM token)."""
    student = student_logps.detach().to(torch.float32)
    teacher = teacher_logps.detach().to(device = student.device, dtype = torch.float32)
    diff = student - teacher
    keep = mask.to(device = student.device).bool() & torch.isfinite(diff)
    return torch.where(keep, -float(coef) * diff, 0.0)


def _rows_per_chunk(
    seq_len,
    vocab_size,
    budget = 1 << 28,
):
    return max(1, int(budget // max(1, seq_len * vocab_size)))


def _terminal_gap(route, hidden, targets, terminal_ids, temperature):
    """``logsumexp_t z_t - z_target`` over terminal ids only (target must be one): the softmax normaliser cancels."""
    from ._server_distillation import _transformed_logits

    head, (multiply, divide, softcap), _ = route
    hidden = hidden.to(head.weight.device)
    ids = terminal_ids.to(head.weight.device)
    z = _transformed_logits(
        hidden,
        head,
        ids.unsqueeze(0).expand(hidden.shape[0], -1),
        temperature,
        multiply,
        divide,
        softcap,
    ).to(torch.float32)
    where = (targets.to(ids.device).unsqueeze(1) == ids.unsqueeze(0)).to(torch.int8).argmax(dim = 1)
    return torch.logsumexp(z, dim = -1) - z.gather(1, where.unsqueeze(1)).squeeze(1)


def _columns_per_chunk(
    rows,
    vocab_size,
    budget = 1 << 25,
):
    # Completion columns scored at once: the float32 [rows, columns, V] gather and log_softmax stay near
    # budget * 4 bytes each instead of growing with the completion length.
    return max(1, int(budget // max(1, rows * vocab_size)))


def _distributed_world():
    try:
        import torch.distributed as dist
    except Exception:
        return None
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return None
    return dist


def _max_over_ranks(value, device):
    """The largest ``value`` over all ranks (one tiny all_reduce), or ``value`` when not distributed."""
    dist = _distributed_world()
    if dist is None:
        return value
    backend = str(dist.get_backend()).lower()
    if backend == "gloo":
        device = torch.device("cpu")
    elif device.type == "cpu" and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    t = torch.tensor([int(value)], dtype = torch.int64, device = device)
    dist.all_reduce(t, op = dist.ReduceOp.MAX)
    return int(t.item())


def forwards_are_collective(*models):
    """True when a forward of any of ``models`` runs collectives (FSDP / ZeRO-3 gathers, tensor / expert parallel
    all-reduces and all-to-alls), so every rank must run the same number of forwards."""
    if _distributed_world() is None:
        return False
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective
    except Exception:
        # An older unsloth_zoo: keep every rank in step whenever training is distributed.
        return True
    for model in models:
        model = (
            model.__dict__.get("_unsloth_student", model)
            if isinstance(model, torch.nn.Module)
            else model
        )
        if not isinstance(model, torch.nn.Module):
            continue
        try:
            if grpo_forwards_are_collective(model):
                return True
        except Exception:
            return True
    return False


# Chunks scored from hidden states through the zoo head kernel vs from materialised logits (an engagement count).
SCORING_ROUTES = {"hidden_states": 0, "logits": 0}


def _hidden_state_route(model):
    """``(head, (multiply, divide, softcap), kernel)`` when ``model`` can be scored from its final hidden states, else
    None. The kernel computes the head chunk by chunk in float32, so no ``[rows, columns, vocab]`` tensor is formed.
    ``UNSLOTH_OPD_FUSED_SCORING=0`` turns it off."""
    if os.environ.get("UNSLOTH_OPD_FUSED_SCORING", "1") == "0":
        return None
    try:
        from ._fused_rl_logprobs import _kernel, fused_head

        # A sharded head is never read directly; teacher_model = "base" holds no modules, so check its student.
        # Pure expert parallel shards only routed experts; the head stays a replicated Linear.
        modes = _native_parallel_modes(_unwrap(model.__dict__.get("_unsloth_student", model)))
        # FSDP2 reshards the head after the forward: score it from the forward's logits instead.
        vocab_route = (
            _vocab_parallel_route(model)
            if "tensor parallel" in modes and "FSDP2" not in modes
            else None
        )
        if vocab_route is not None:
            return vocab_route
        if modes and modes != ["expert parallel"]:
            return None
        head, transforms, _ = fused_head(model)
        kernel = _kernel()
        if modes and head is not None and _sharded_head(head):
            return None
    except Exception:
        return None
    if head is None or transforms is None or kernel is None:
        return None
    return head, transforms, kernel


def _vocab_parallel_route(model):
    from .dpo import _global_module_hooks
    from .rl_replacements import _unsloth_pref_logit_transforms
    from .tp_native import (
        _vocab_logprobs_enabled,
        vocab_parallel_active,
        vocab_parallel_masked_logprobs,
    )

    if not _vocab_logprobs_enabled():
        return None
    # teacher_model="base" holds no modules: its head is the student's.
    unwrapped = _unwrap(model.__dict__.get("_unsloth_student", model))
    get_head = getattr(unwrapped, "get_output_embeddings", None)
    head = get_head() if get_head is not None else None
    if not isinstance(head, torch.nn.Module) or not vocab_parallel_active(head):
        return None
    if (
        _global_module_hooks()
        or head._forward_hooks
        or head._forward_pre_hooks
        or head._backward_hooks
        or getattr(head, "_backward_pre_hooks", None)
    ):
        return None
    # The sharded scorer normalizes over every row, padding included: score a padded head from the gathered logits.
    rows = head.__dict__["_unsloth_vocab_rows"][2]
    if _logical_head_vocab(model, rows) < rows:
        return None
    transforms = _unsloth_pref_logit_transforms(unwrapped)
    if transforms is None:
        return None

    student = model.__dict__.get("_unsloth_student")
    adapter_off = student is not None and getattr(model, "_unsloth_adapter_off_teacher", False)

    def kernel(hidden, weight, targets, **kwargs):
        # the base teacher runs with the adapter off, and so must its head projection.
        with _adapter_off(student) if adapter_off else contextlib.nullcontext():
            return vocab_parallel_masked_logprobs(hidden, weight, targets, head = head, **kwargs)

    kernel._unsloth_vocab_parallel = True
    return head, transforms, kernel


def _sharded_head(head):
    weight = getattr(head, "weight", None)
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        DTensor = ()
    if isinstance(weight, DTensor) or head.__dict__.get("_unsloth_tp_style") is not None:
        return True
    return any(
        getattr(weight, name, None) is not None for name in ("_unsloth_tp_layout", "_unsloth_ep")
    )


def _returns_hidden_states(model, tensor, head):
    try:
        from .rl_replacements import _unsloth_pref_returns_hidden_states
        return bool(_unsloth_pref_returns_hidden_states(_unwrap(model), tensor, head.weight))
    except Exception:
        return False


def _hidden_state_logps(route, hidden, targets, mask, temperature):
    head, (multiply, divide, softcap), kernel = route
    return kernel(
        hidden.to(head.weight.device),
        head.weight,
        targets.to(head.weight.device),
        bias = head.bias,
        mask = mask.to(head.weight.device),
        temperature = 1.0 if temperature is None else float(temperature),
        logit_scale_multiply = multiply,
        logit_scale_divide = divide,
        logit_softcapping = softcap,
    ).to(torch.float32)


def _autocast(device, dtype):
    if dtype is not None and device.type in ("cuda", "xpu", "cpu"):
        return torch.autocast(device_type = device.type, dtype = dtype)
    return contextlib.nullcontext()


def _no_op_forward(model, device, autocast):
    # A padding chunk on a rank with fewer rows than another: one token, so its collectives match the other ranks'.
    ids = torch.zeros((1, 1), dtype = torch.long, device = device)
    with autocast:
        model(input_ids = ids, attention_mask = torch.ones_like(ids), use_cache = False)


@torch.no_grad()
def score_completion_logps(
    model,
    prompt_ids,
    prompt_mask,
    completion_ids,
    completion_mask,
    temperature = 1.0,
    autocast_dtype = None,
    rows_per_chunk = None,
    sync_chunks = False,
    columns_per_chunk = None,
    terminal_ids = None,
    terminal_gap = False,
    score_mask = None,
):
    """Per-token log-probs of ``completion_ids`` under ``model`` in the completion layout ``[B, C]``.

    Each left-padded row is rolled to start at column 0 first: Unsloth's training forward drops the 2D attention mask
    (#11885), and with right padding the causal mask alone already keeps pads out of every real token's context.

    ``sync_chunks``: every rank runs the largest chunk count of any rank, padding with one-token forwards, for models
    whose forwards are collectives (``forwards_are_collective``). The chunk count follows the rank's own length.

    ``terminal_ids``: where the target is one of these ids, the log of their summed probability replaces the token's.
    With ``terminal_gap`` the result is that value minus the token's own log-prob there and 0 everywhere else.

    ``score_mask``: tokens to score (default ``completion_mask``); the rest stay in context, get 0, and skip the head."""
    if score_mask is None or score_mask.shape != completion_mask.shape:
        score_mask = completion_mask
    input_ids = torch.cat([prompt_ids, completion_ids], dim = 1)
    attention_mask = torch.cat([prompt_mask, completion_mask], dim = 1).to(torch.long)
    B, L = input_ids.shape
    P, C = prompt_ids.shape[1], completion_ids.shape[1]
    out = torch.zeros(B, C, dtype = torch.float32, device = completion_ids.device)
    empty = B == 0 or C == 0
    if empty and not sync_chunks:
        return out
    # A teacher on another device than the rollout: run it where its embeddings live.
    device = input_ids.device
    get_embed = getattr(model, "get_input_embeddings", None)
    try:
        device = get_embed().weight.device if callable(get_embed) else device
    except Exception:
        pass
    if empty:
        for _ in range(_max_over_ranks(0, device)):
            _no_op_forward(model, device, _autocast(device, autocast_dtype))
        return out
    left_pad = (attention_mask.cumsum(dim = 1) == 0).sum(dim = 1)
    roll = (torch.arange(L, device = input_ids.device).unsqueeze(0) + left_pad.unsqueeze(1)) % L
    ids = input_ids.gather(1, roll)
    att = attention_mask.gather(1, roll)
    # Completion token j sits at P + j - left_pad after the roll, so the logit predicting it is one column earlier.
    pos = (P - 1 - left_pad).unsqueeze(1) + torch.arange(C, device = input_ids.device).unsqueeze(0)
    pos = pos.clamp(min = 0)
    # Rows are right padded after the roll, so each chunk's forward stops at its longest row (causal: context unchanged).
    spans = (att * torch.arange(1, L + 1, device = att.device)).amax(dim = 1).clamp(min = 1).tolist()
    ids, att, pos = ids.to(device), att.to(device), pos.to(device)
    head = None
    get_head = getattr(model, "get_output_embeddings", None)
    if callable(get_head):
        head = get_head()
    vocab = getattr(getattr(head, "weight", None), "shape", (None,))[0]
    # A head padded past unpadded_vocab_size: the padding rows are not tokens, so scores normalize over the logical vocab.
    logical = _logical_head_vocab(model, vocab)
    # Only the columns from each chunk's earliest predicting position on reach the head (logits_to_keep), so the
    # teacher's logits memory and head FLOPs scale with the completion, not the prompt. The chunk size stays sized by
    # the full length, so a chunk's peak never exceeds a full-width one's even when its rows are all long.
    if rows_per_chunk is None:
        rows_per_chunk = _rows_per_chunk(L, vocab or 1 << 17)
    pass_keep = True
    autocast = _autocast(ids.device, autocast_dtype)
    n_chunks = -(-B // rows_per_chunk)
    total_chunks = _max_over_ranks(n_chunks, device) if sync_chunks else n_chunks
    # Hidden states through the zoo head kernel, with the model's own logit scale and softcap, when the head is a plain
    # dense projection: the [rows, keep, V] logits (2.3 GiB per 8K-token row at a 152K vocab) are never formed. A forward
    # that ignores the flag returns real logits, which are scored as before; with no route the forward is asked for
    # real logits, since UNSLOTH_RETURN_HIDDEN_STATES would otherwise skip the scaling and softcapping.
    route = _hidden_state_route(model) if vocab is not None else None
    # a vocab-sharded head cannot gather terminal columns: per-terminal-id log-probs instead.
    gather_gap = os.environ.get("UNSLOTH_OPD_TERMINAL_GATHER", "1") != "0" and not (
        route is not None and getattr(route[2], "_unsloth_vocab_parallel", False)
    )
    prior_hidden_states = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1" if route is not None else "0"
    try:
        for chunk in range(total_chunks):
            if chunk >= n_chunks:
                _no_op_forward(model, device, autocast)
                continue
            start = chunk * rows_per_chunk
            rows = slice(start, start + rows_per_chunk)
            span = int(max(spans[rows]))
            chunk_pos = pos[rows].clamp(max = span - 1)
            keep = span - int(chunk_pos.min())
            kwargs = {"logits_to_keep": keep} if pass_keep and keep < span else {}
            with autocast:
                try:
                    outputs = model(
                        input_ids = ids[rows, :span],
                        attention_mask = att[rows, :span],
                        use_cache = False,
                        **kwargs,
                    )
                except TypeError as error:
                    # A forward without logits_to_keep (custom or pre-4.50 model): score the full width.
                    if not kwargs or "logits_to_keep" not in str(error):
                        raise
                    pass_keep = False
                    outputs = model(
                        input_ids = ids[rows, :span], attention_mask = att[rows, :span], use_cache = False
                    )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            if route is not None and _returns_hidden_states(model, logits, route[0]):
                del outputs
                width = logits.shape[1]
                if width != span and width != keep:
                    raise RuntimeError(
                        f"Unsloth: distillation scoring asked for the last {keep} of {span} hidden-state columns, but "
                        f"the forward returned {width}."
                    )
                index = (chunk_pos - (span - width)).to(logits.device)
                hidden = logits.gather(1, index.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
                del logits
                targets = completion_ids[rows].to(hidden.device)
                keep_mask = score_mask[rows].to(hidden.device).bool()
                if terminal_ids is not None and gather_gap:
                    is_terminal = torch.isin(targets, terminal_ids.to(targets.device)) & keep_mask
                    gap = torch.zeros(targets.shape, dtype = torch.float32, device = targets.device)
                    if bool(is_terminal.any()):
                        gap[is_terminal] = _terminal_gap(
                            route,
                            hidden[is_terminal],
                            targets[is_terminal],
                            terminal_ids,
                            temperature,
                        ).to(gap.device)
                    if terminal_gap:
                        token = gap
                    else:
                        # Stop rows: log sum_{t in terminal ids} p_t = log p_target + gap.
                        token = _hidden_state_logps(route, hidden, targets, keep_mask, temperature)
                        token = token + gap.to(token.device)
                    out[rows] = token.to(out.device)
                    SCORING_ROUTES["hidden_states"] += 1
                    del hidden, token
                    continue
                if terminal_ids is not None:
                    ids_t = terminal_ids.to(targets.device)
                    is_terminal = torch.isin(targets, ids_t) & keep_mask
                    # TP-replicated inputs keep every rank on the same branch below, so the collectives match.
                    token = (
                        torch.zeros(targets.shape, dtype = torch.float32, device = targets.device)
                        if terminal_gap
                        else _hidden_state_logps(route, hidden, targets, keep_mask, temperature)
                    )
                    if bool(is_terminal.any()):
                        # Only the stop positions need the set's log-probs: one small kernel call per terminal id.
                        h_t = hidden[is_terminal]
                        ones = torch.ones(h_t.shape[0], dtype = torch.bool, device = targets.device)
                        per_id = [
                            _hidden_state_logps(
                                route,
                                h_t,
                                torch.full(
                                    (h_t.shape[0],),
                                    int(t),
                                    dtype = targets.dtype,
                                    device = targets.device,
                                ),
                                ones,
                                temperature,
                            )
                            for t in ids_t.tolist()
                        ]
                        merged = torch.logsumexp(torch.stack(per_id, dim = -1), dim = -1)
                        if terminal_gap:
                            own = _hidden_state_logps(
                                route, h_t, targets[is_terminal], ones, temperature
                            )
                            merged = merged - own
                        token[is_terminal] = merged.to(token.device, token.dtype)
                else:
                    token = _hidden_state_logps(route, hidden, targets, keep_mask, temperature)
                out[rows] = token.to(out.device)
                SCORING_ROUTES["hidden_states"] += 1
                del hidden, token
                continue
            SCORING_ROUTES["logits"] += 1
            if logical != vocab and logits.shape[-1] == vocab:
                # The forward kept the padding columns: drop them before log_softmax (a view, no copy).
                logits = logits[..., :logical]
            if vocab is not None and logits.shape[-1] != logical:
                raise RuntimeError(
                    f"Unsloth: distillation scoring expected logits over {logical} tokens, but the forward "
                    f"returned a last dimension of {logits.shape[-1]}."
                )
            # A forward ignoring logits_to_keep returns all span columns: index from the real width.
            width = logits.shape[1]
            if width != span and width != keep:
                raise RuntimeError(
                    f"Unsloth: distillation scoring asked for the last {keep} of {span} logit columns, but the forward "
                    f"returned {width}."
                )
            del outputs
            index = (chunk_pos - (span - width)).to(logits.device)
            targets = completion_ids[rows].to(logits.device)
            n_rows, V = index.shape[0], logits.shape[-1]
            if terminal_gap and terminal_ids is not None:
                # The vocabulary normalizer cancels in log P(stop set) - log P(sampled stop).
                # Read only the stop columns, not a float32 [rows, columns, vocab] softmax.
                ids_t = terminal_ids.to(logits.device)
                row = torch.arange(n_rows, device = logits.device)[:, None, None]
                stops = logits[row, index.unsqueeze(-1), ids_t].float()
                matches = targets.unsqueeze(-1) == ids_t
                own = matches.to(torch.int8).argmax(dim = -1, keepdim = True)
                diff = stops - stops.gather(-1, own)
                if temperature is not None and temperature != 1.0:
                    diff = diff / temperature
                gap = torch.where(matches.any(-1), torch.logsumexp(diff, dim = -1), 0.0)
                out[rows] = gap.to(out.device)
                del logits
                continue
            step = columns_per_chunk or _columns_per_chunk(n_rows, V)
            # Completion columns a slice at a time: log_softmax is per position, so each slice's values are the
            # full-width ones, while the float32 copies stay [rows, step, V] instead of [rows, C, V].
            for c0 in range(0, C, step):
                cols = slice(c0, c0 + step)
                picked = logits.gather(1, index[:, cols].unsqueeze(-1).expand(-1, -1, V)).to(
                    torch.float32
                )
                if temperature is not None and temperature != 1.0:
                    picked = picked / temperature
                logps = torch.log_softmax(picked, dim = -1)
                del picked
                token = logps.gather(-1, targets[:, cols].unsqueeze(-1)).squeeze(-1)
                if terminal_ids is not None:
                    ids_t = terminal_ids.to(logps.device)
                    merged = torch.logsumexp(logps.index_select(-1, ids_t), dim = -1)
                    is_terminal = torch.isin(targets[:, cols], ids_t)
                    token = torch.where(is_terminal, merged, token)
                out[rows, cols] = token.to(out.device)
                del logps, token
            del logits
    finally:
        if prior_hidden_states is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior_hidden_states
    return out.masked_fill(~score_mask.to(out.device).bool(), 0.0)


def _autocast_dtype(trainer):
    if getattr(trainer, "_autocast_enabled", None) is not None:
        return trainer._autocast_dtype if trainer._autocast_enabled else None
    args = getattr(trainer, "args", None)
    if getattr(args, "bf16", False):
        return torch.bfloat16
    if getattr(args, "fp16", False):
        return torch.float16
    return None


def _logical_head_vocab(model, rows):
    """``rows`` (the head's output rows), or ``unpadded_vocab_size`` when the head is padded past it."""
    if rows is None:
        return None
    # teacher_model = "base" holds no modules: its config is the student's.
    config, text_config = _configs(
        _unwrap(getattr(model, "__dict__", {}).get("_unsloth_student", model))
    )
    for holder in (config, text_config):
        unpadded = getattr(holder, "unpadded_vocab_size", None)
        if type(unpadded) is int and 0 < unpadded < rows:
            return unpadded
    return rows


def _configs(model):
    """``(config, text config)`` of ``model``; either may be None."""
    config = getattr(model, "config", None)
    if config is None:
        # A PEFT model forwards its config; read the causal LM it wraps when the wrapper does not.
        config = getattr(getattr(getattr(model, "base_model", None), "model", None), "config", None)
    try:
        return config, config.get_text_config()
    except Exception:
        return config, config


def _vocab_size(model):
    """The logical vocab size: ``unpadded_vocab_size`` when the config pads the head past it, else ``vocab_size``."""
    vocab = getattr(_configs(model)[1], "vocab_size", None)
    return _logical_head_vocab(model, vocab) if type(vocab) is int else vocab


def grpo_check_sampler_kl(trainer):
    """The sync GRPO sampler KL lives in unsloth_zoo's grpo_compute_loss: refuse an older zoo, which would drop it."""
    args = getattr(trainer, "args", None)
    coef = float(getattr(args, "unsloth_sampler_kl_coef", 0.0) or 0.0)
    estimator = getattr(args, "unsloth_sampler_kl_estimator", None) or "k1"
    if not (0.0 <= coef < float("inf")):
        raise ValueError(
            f"Unsloth: unsloth_sampler_kl_coef must be a finite float >= 0, not {coef!r}."
        )
    if estimator not in ("k1", "k3"):
        raise ValueError(
            f"Unsloth: unsloth_sampler_kl_estimator must be 'k1' or 'k3', not {estimator!r}."
        )
    if coef != 0.0:
        _require_zoo("GRPO_SAMPLER_KL", "unsloth_sampler_kl_coef")
        _refuse_subclass_objective(trainer, "unsloth_sampler_kl_coef")
    return coef


def _refuse_subclass_objective(trainer, option):
    # A GRPO subclass with its own _compute_loss (TRL's GMPOTrainer) never reaches the fused loss these join.
    try:
        from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss
    except Exception:
        return
    if grpo_subclass_compute_loss(trainer) is not None:
        raise ValueError(
            f"Unsloth: {option} is applied in Unsloth's GRPO loss, but {type(trainer).__name__} overrides "
            "_compute_loss with its own objective, which would ignore it."
        )


def _refuse_unreconstructable_sampler(trainer, rescoring = False):
    # Rescoring the sampled tokens over the full vocabulary at args.temperature is not the sampler under generation
    # filters, penalties or a temperature override. vLLM's sampling logprobs avoid the rescoring, so setup skips vLLM;
    # the first rollout that comes without them (an older TRL with the IS correction off) checks with rescoring = True.
    args = getattr(trainer, "args", None)
    if not rescoring and getattr(trainer, "use_vllm", getattr(args, "use_vllm", False)):
        return
    defaults = {
        "top_k": (None, 0, -1),
        "top_p": (None, 1, 1.0),
        "min_p": (None, 0, 0.0),
        "repetition_penalty": (None, 1, 1.0),
    }
    temperature = getattr(args, "temperature", 1.0)
    used = set()
    for source in (
        args,
        getattr(args, "vllm_sampling_params", None),
        getattr(args, "generation_kwargs", None),
    ):
        if source is None:
            continue
        read = (
            source.get
            if isinstance(source, dict)
            else (lambda k, d = None, src = source: getattr(src, k, d))
        )
        used |= {k for k, ok in defaults.items() if read(k, None) not in ok}
        if source is not args and read("temperature", None) not in (None, temperature):
            used.add("a temperature override")
    if used:
        raise ValueError(
            f"Unsloth: unsloth_distillation_coef rescores the sampled tokens over the full vocabulary at "
            f"args.temperature when the rollout has no sampling logprobs, which does not reproduce the sampler under "
            f"{', '.join(sorted(used))}. Use vLLM with its sampling logprobs (vllm_importance_sampling_correction = "
            "True) or leave those at their defaults."
        )


def _refuse_untruncated_filtered_logps(trainer):
    # Colocated vLLM with the IS correction returns pre-truncation logprobs (zoo #2794); under top_k / top_p / min_p
    # those are not the sampler's, so they cannot stand in for q.
    try:
        from unsloth_zoo.rl_replacements import (
            grpo_rollout_logprobs_untruncated,
            grpo_sampling_support,
        )
    except Exception:
        return
    if grpo_rollout_logprobs_untruncated(trainer) and grpo_sampling_support(trainer) is not None:
        raise ValueError(
            "Unsloth: unsloth_distillation_coef needs the sampler's own logprobs, but this vLLM engine returns them "
            "from before top_k / top_p / min_p. Set UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS=0 (vLLM's processed logprobs "
            "over the kept tokens) or sample without those filters."
        )


def _require_zoo(flag, option):
    try:
        import unsloth_zoo.rl_replacements as _zoo_rl
    except Exception:
        _zoo_rl = None
    if not getattr(_zoo_rl, flag, False):
        raise RuntimeError(
            f"Unsloth: {option} needs a newer unsloth_zoo. Please upgrade: pip install -U unsloth_zoo"
        )


_VISION_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_attention_mask",
    "image_sizes",
    "pixel_values_videos",
)


def grpo_setup_distillation(trainer, teacher_model = None):
    """Validate the GRPO distillation config once, after TRL's __init__; returns the coefficient (0 = off)."""
    args = getattr(trainer, "args", None)
    coef = float(getattr(args, "unsloth_distillation_coef", 0.0) or 0.0)
    if not (0.0 <= coef < float("inf")):
        raise ValueError(
            f"Unsloth: unsloth_distillation_coef must be a finite float >= 0, not {coef!r}."
        )
    trainer._unsloth_distillation_coef = coef
    trainer._unsloth_distillation_teacher = None
    trainer._unsloth_distillation_terminal_ids = None
    terminal = getattr(args, "unsloth_distillation_terminal_tokens", None)
    if coef == 0.0:
        if teacher_model is not None:
            raise ValueError(
                "Unsloth: GRPOTrainer got a teacher_model but unsloth_distillation_coef is 0."
            )
        if terminal:
            raise ValueError(
                "Unsloth: unsloth_distillation_terminal_tokens is set but unsloth_distillation_coef is 0."
            )
        return coef
    # Per-token advantages must be realigned to the zoo's left-packed loss layout.
    _require_zoo("GRPO_TOKEN_ADVANTAGES", "unsloth_distillation_coef")
    _refuse_subclass_objective(trainer, "unsloth_distillation_coef")
    _refuse_unreconstructable_sampler(trainer)
    if teacher_model is None:
        teacher_model = getattr(args, "unsloth_distillation_teacher", None) or ADAPTER_OFF_TEACHER
    if isinstance(teacher_model, str):
        if not is_adapter_off_teacher(teacher_model):
            raise ValueError(
                "Unsloth: unsloth_distillation_teacher takes 'base' (the adapter-off base model). Pass any other "
                "teacher as a loaded model: GRPOTrainer(..., teacher_model = teacher)."
            )
        # Through resolve_teacher_model, which refuses DeepSpeed / FSDP sharding as for GKD. Native FSDP2 / tensor /
        # expert parallel are fine here: scoring runs whole forwards, the same number on every rank.
        teacher = resolve_teacher_model(
            ADAPTER_OFF_TEACHER, trainer.model, args, "GRPOTrainer", sharded_forward_ok = True
        )
    else:
        teacher = teacher_model
        if isinstance(teacher, torch.nn.Module):
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
        s_vocab, t_vocab = _vocab_size(_unwrap(trainer.model)), _vocab_size(teacher)
        if s_vocab is not None and t_vocab is not None and s_vocab != t_vocab:
            raise ValueError(
                f"Unsloth: the student has vocab_size {s_vocab} but the teacher has {t_vocab}. On-policy distillation "
                "compares per-token log-probs, so the teacher needs the student's tokenizer."
            )
        student_tokenizer = getattr(trainer, "processing_class", None)
        if student_tokenizer is None:
            student_tokenizer = getattr(trainer, "tokenizer", None)
        check_teacher_tokenizer(teacher, student_tokenizer, "GRPOTrainer")
    trainer._unsloth_distillation_teacher = teacher
    if terminal:
        trainer._unsloth_distillation_terminal_ids = _resolve_terminal_ids(trainer, terminal)
        # The student's own mass on the other terminal tokens is rescored at args.temperature.
        _refuse_unreconstructable_sampler(trainer, rescoring = True)
        _refuse_terminal_sampler_edits(trainer)
    return coef


def _refuse_terminal_sampler_edits(trainer):
    # vLLM edits that change the relative odds of the terminal tokens (by output history or by id) are not in the
    # student rescoring, so log q(token) + log p(set) - log p(token) would not be the sampler's log q(set).
    args = getattr(trainer, "args", None)
    used = set()
    for source in (
        args,
        getattr(args, "vllm_sampling_params", None),
        getattr(args, "generation_kwargs", None),
    ):
        if source is None:
            continue
        read = (
            source.get
            if isinstance(source, dict)
            else (lambda k, d = None, src = source: getattr(src, k, d))
        )
        for key in ("presence_penalty", "frequency_penalty"):
            if float(read(key, 0.0) or 0.0) != 0.0:
                used.add(key)
        for key in ("logit_bias", "allowed_token_ids", "bad_words"):
            if read(key, None):
                used.add(key)
    if used:
        raise ValueError(
            "Unsloth: unsloth_distillation_terminal_tokens rescores the student's terminal mass without "
            f"{', '.join(sorted(used))}, so it would not match the sampler. Leave those unset or drop the terminal set."
        )


def _resolve_terminal_ids(trainer, terminal):
    """``unsloth_distillation_terminal_tokens`` (comma separated string, or a list of tokens / ids) -> LongTensor."""
    items = terminal.split(",") if isinstance(terminal, str) else list(terminal)
    tokenizer = getattr(trainer, "processing_class", None)
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    vocab = _vocab_size(_unwrap(trainer.model))
    ids = []
    for item in items:
        if isinstance(item, str):
            item = item.strip()
            if not item:
                continue
            convert = getattr(tokenizer, "convert_tokens_to_ids", None)
            if convert is None:
                raise ValueError(
                    f"Unsloth: unsloth_distillation_terminal_tokens got {item!r} but the trainer has no tokenizer to "
                    "map it; pass token ids instead."
                )
            token_id = convert(item)
            unk = getattr(tokenizer, "unk_token_id", None)
            if not isinstance(token_id, int) or (
                unk is not None
                and token_id == unk
                and item != getattr(tokenizer, "unk_token", None)
            ):
                raise ValueError(
                    f"Unsloth: unsloth_distillation_terminal_tokens: {item!r} is not a single token of this tokenizer."
                )
        else:
            token_id = item
        if (
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or token_id < 0
            or (vocab is not None and token_id >= vocab)
        ):
            raise ValueError(
                f"Unsloth: unsloth_distillation_terminal_tokens: {item!r} is not a token id of this model."
            )
        if token_id not in ids:
            ids.append(token_id)
    if len(ids) < 2:
        raise ValueError(
            "Unsloth: unsloth_distillation_terminal_tokens needs at least two distinct tokens, for example "
            "'<|im_end|>,<|endoftext|>'."
        )
    return torch.tensor(ids, dtype = torch.long)


def grpo_add_distillation_advantages(trainer, output):
    """Score the rollout under the teacher and store the per-token distillation advantages in ``output``."""
    coef = getattr(trainer, "_unsloth_distillation_coef", 0.0)
    teacher = getattr(trainer, "_unsloth_distillation_teacher", None)
    if not coef or teacher is None or not isinstance(output, dict):
        return output
    if any(output.get(k, None) is not None for k in _VISION_KEYS):
        raise NotImplementedError("Unsloth: GRPO on-policy distillation supports text models only.")
    prompt_ids, prompt_mask = output["prompt_ids"], output["prompt_mask"]
    completion_ids, completion_mask = output["completion_ids"], output["completion_mask"]
    dtype = _autocast_dtype(trainer)
    student = _unwrap(trainer.accelerator.unwrap_model(trainer.model))
    # Each rank's chunk count follows its own rollout length: under collective forwards all ranks run the largest.
    sync = forwards_are_collective(student, teacher)
    student_logps = output.get("sampling_per_token_logps", None)
    if student_logps is not None:
        _refuse_untruncated_filtered_logps(trainer)
    rescore = student_logps is None or student_logps.shape != completion_ids.shape
    if rescore:
        # No sampling logprobs: the policy sampled the tokens itself, at the trainer's temperature.
        _refuse_unreconstructable_sampler(trainer, rescoring = True)
    terminal = getattr(trainer, "_unsloth_distillation_terminal_ids", None)
    # Tool output is context only: neither head scores it.
    mask = completion_mask
    tool_mask = output.get("tool_mask", None)
    if tool_mask is not None and tool_mask.shape == completion_mask.shape:
        mask = completion_mask * tool_mask
    # Sampling logprobs under a terminal set: one student pass adds its mass on the set's other tokens at the stops.
    gap = terminal is not None and not rescore
    student_pass = rescore or gap
    # Every rank joins this all_reduce, rescoring or not.
    any_pass = _max_over_ranks(int(student_pass), completion_ids.device) if sync else student_pass
    if any_pass:
        # A rank that has its sampling logprobs while another rescores runs padding forwards only (zero rows).
        rows = slice(None) if student_pass else slice(0, 0)
        scored = score_completion_logps(
            student,
            prompt_ids[rows],
            prompt_mask[rows],
            completion_ids[rows],
            completion_mask[rows],
            temperature = getattr(trainer.args, "temperature", 1.0),
            autocast_dtype = dtype,
            sync_chunks = sync,
            terminal_ids = terminal,
            terminal_gap = gap,
            score_mask = mask[rows],
        )
        if rescore:
            student_logps = scored
        elif gap:
            student_logps = student_logps.to(torch.float32) + scored.to(student_logps.device)
    # The teacher is scored untempered: the advantage is then the reverse KL of the sampler against the teacher.
    teacher_logps = score_completion_logps(
        teacher,
        prompt_ids,
        prompt_mask,
        completion_ids,
        completion_mask,
        temperature = 1.0,
        autocast_dtype = dtype,
        sync_chunks = sync,
        terminal_ids = terminal,
        score_mask = mask,
    )
    advantages = on_policy_distillation_advantages(student_logps, teacher_logps, mask, coef)
    output["unsloth_distillation_advantages"] = advantages
    try:
        _log_teacher_kl(trainer, advantages, mask, coef)
    except Exception:
        pass
    return output


def _log_teacher_kl(trainer, advantages, mask, coef):
    # Tinker's teacher_kl: the mean per-token log q - log p_teacher over the sampled tokens.
    mask = mask.to(torch.float32)
    stats = torch.stack([(-advantages / coef * mask).sum(), mask.sum()])
    stats = (
        trainer.accelerator.reduce(stats, reduction = "sum")
        if trainer.accelerator.num_processes > 1
        else stats
    )
    mode = "train" if trainer.model.training else "eval"
    metrics = getattr(trainer, "_metrics", None)
    if isinstance(metrics, dict) and mode in metrics:
        metrics[mode]["distillation/teacher_kl"].append((stats[0] / stats[1].clamp(min = 1.0)).item())


def wrap_grpo_on_policy_distillation(trainer_cls):
    original = getattr(trainer_cls, "_generate_and_score_completions", None)
    if original is None or getattr(original, "_unsloth_distillation_wrapped", False):
        return

    @functools.wraps(original)
    def _generate_and_score_completions(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        if getattr(self, "_unsloth_distillation_coef", 0.0):
            output = grpo_add_distillation_advantages(self, output)
        return output

    _generate_and_score_completions._unsloth_distillation_wrapped = True
    trainer_cls._generate_and_score_completions = _generate_and_score_completions


def sampler_kl_per_token(
    log_probs,
    sampler_log_probs,
    estimator = "k1",
):
    """Tinker stable_reinforce KL(q || p) per sampled token: k1 = log q - log p, k3 = r - 1 - log r, r = p / q."""
    log_ratio = torch.clamp(log_probs - sampler_log_probs, min = -20.0, max = 20.0)
    if estimator == "k3":
        return torch.expm1(log_ratio) - log_ratio
    return -log_ratio
