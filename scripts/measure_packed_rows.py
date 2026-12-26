# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which causal LM classes of Transformers keep packed documents apart, measured on tiny random copies.

    python scripts/measure_packed_rows.py measure OUT.json [--shard I/N]   # once per Transformers version
    python scripts/measure_packed_rows.py loaded OUT.json [--alone]        # adds to OUT.json, minutes on a CPU
    python scripts/measure_packed_rows.py write OUT.json [OUT.json ...]    # unsloth/_packed_rows_measured.py

`write` keeps what it does not measure again, so a new Transformers version needs only its own OUT.json. A class goes
on the list when it is clean with sdpa and eager (or with eager alone if it has no sdpa) and as Unsloth loads it, on
every version measured. `loaded` matters because Unsloth replaces parts of some classes: its gpt-oss mixes documents,
the one of Transformers does not."""

import argparse
import gc
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

VOCAB = 160
TARGET = Path(__file__).resolve().parents[1] / "unsloth" / "_packed_rows_measured.py"
# Changing the first document may move the second one by this much of what it moves without a border.
_LIMIT = 1e-3
# Composite configs that ignore the small sizes would build the full model.
_LARGEST = 20_000_000

_SMALL = {
    **dict.fromkeys(("vocab_size", "vocab_size_per_layer_input"), VOCAB),
    **dict.fromkeys(
        ("hidden_size", "n_embd", "d_model", "word_embed_proj_dim", "embedding_size"), 64
    ),
    **dict.fromkeys(("intermediate_size", "ffn_dim", "n_inner", "d_ff", "ffn_hidden_size"), 128),
    **dict.fromkeys(
        (
            "num_attention_heads",
            "n_head",
            "num_heads",
            "decoder_attention_heads",
            "encoder_attention_heads",
        ),
        4,
    ),
    **dict.fromkeys(("num_key_value_heads", "multi_query_group_num"), 2),
    **dict.fromkeys(("max_position_embeddings", "n_positions", "n_ctx", "seq_length"), 512),
    **dict.fromkeys(("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"), 4),
    **dict.fromkeys(("num_experts_per_tok", "moe_k", "moe_top_k", "moe_topk"), 2),
    **dict.fromkeys(
        ("moe_intermediate_size", "expert_ffn_hidden_size", "shared_expert_intermediate_size"), 32
    ),
    **dict.fromkeys(
        (
            "n_shared_experts",
            "num_shared_experts",
            "first_k_dense_replace",
            "n_group",
            "topk_group",
        ),
        1,
    ),
    **dict.fromkeys(
        (
            "head_dim",
            "attention_head_size",
            "q_lora_rank",
            "kv_lora_rank",
            "v_head_dim",
            "hidden_size_per_layer_input",
            "query_pre_attn_scalar",
        ),
        16,
    ),
    **dict.fromkeys(("qk_rope_head_dim", "qk_nope_head_dim", "rotary_dim"), 8),
    **dict.fromkeys(
        (
            "attention_dropout",
            "residual_dropout",
            "activation_dropout",
            "hidden_dropout",
            "hidden_dropout_prob",
            "attention_probs_dropout_prob",
            "dropout",
            "layerdrop",
            "resid_pdrop",
            "embd_pdrop",
            "attn_pdrop",
        ),
        0.0,
    ),
    "num_nextn_predict_layers": 0,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "sliding_window": 256,
    "is_decoder": True,
}
_DEPTH = (
    "num_hidden_layers",
    "n_layer",
    "num_layers",
    "n_layers",
    "decoder_layers",
    "encoder_layers",
)
# Some configs refuse one of the values above: tried in this order.
_LEAVE_OUT = (
    (),
    ("head_dim",),
    (
        "qk_rope_head_dim",
        "qk_nope_head_dim",
        "v_head_dim",
        "head_dim",
        "num_key_value_heads",
    ),
    ("layer_types",),
    ("layer_types", "head_dim"),
    ("layer_types", "num_key_value_heads", "head_dim"),
    ("layer_types", "word_embed_proj_dim", "embedding_size"),
)


def causal_lm_classes():
    """{class name: model type} of the installed Transformers."""
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    out = {}
    for model_type, names in sorted(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.items()):
        name = names if isinstance(names, str) else names[0]
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        # Several types can share a class: the one with the class's own config (not a composite's, not a relative's).
        if name not in out or CONFIG_MAPPING[model_type] is getattr(cls, "config_class", None):
            out[name] = model_type
    return out


def _small_values(default, cls, unset):
    """The small values for the attributes `default` has; `unset`: also for those it leaves at None."""

    def has(key):
        try:
            value = getattr(default, key, None)
        except Exception:  # Gemma 4: an attribute that differs per layer
            return False
        return value is not None or (unset and key in vars(default))

    values = {k: v for k, v in _SMALL.items() if has(k) or k in getattr(cls, "attribute_map", {})}
    if "num_experts_per_tok" in vars(default):  # None by default in DeepSeek V2
        values["num_experts_per_tok"] = 2
    if has("qk_rope_head_dim"):
        # Multi-head latent attention has no key / value groups: as many as heads.
        values["num_key_value_heads"] = values.get("num_attention_heads", 4)
    depth = 2
    if isinstance(getattr(default, "layer_types", None), (list, tuple)):
        kinds = list(dict.fromkeys(default.layer_types))
        depth = max(2, len(kinds))
        values["layer_types"] = (kinds * 2)[:depth]
    values.update({k: depth for k in _DEPTH if has(k)})
    if has("num_kv_shared_layers"):  # Gemma 3n: the last layers read another layer's keys
        values["num_kv_shared_layers"] = 0
    if "attention_types" in vars(default):  # GPT-Neo
        values["attention_types"] = [[["global", "local"], depth // 2]]
    return values


def _tiny_configs(model_type):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    cls = CONFIG_MAPPING[model_type]
    default = cls()
    parts = {
        key: value
        for key, value in vars(default).items()
        if key.endswith("_config") and hasattr(value, "to_dict") and hasattr(value, "model_type")
    }
    error = None
    for unset in (False, True):
        values = _small_values(default, cls, unset)
        # Images are not sent, but the vision and audio parts are built too.
        small = {k: type(v)(**_small_values(v, type(v), unset)) for k, v in parts.items()}
        for left_out in _LEAVE_OUT:
            try:
                config = cls(**{k: v for k, v in {**values, **small}.items() if k not in left_out})
            except Exception as e:
                error = e
            else:
                yield config
    if error is not None:
        raise error


def second_document_moves(model):
    """Largest change of the second document's logits when the first one changes: (packed, without a border)."""
    import torch

    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(1)
    a, a2, b = (torch.randint(10, VOCAB, (n,), generator = generator).to(device) for n in (12, 12, 9))
    packed = torch.cat([torch.arange(12), torch.arange(9)])[None].to(device)

    def moves(position_ids):
        with torch.no_grad():
            x, y = (
                model(
                    input_ids = torch.cat([first, b])[None],
                    position_ids = position_ids,
                    use_cache = False,
                ).logits[0, 12:]
                for first in (a, a2)
            )
        return float((x.float() - y.float()).abs().max())

    return moves(packed), moves(torch.arange(21, device = device)[None])


def tiny_model(name, model_type, implementation):
    import torch
    import transformers

    error = None
    try:
        for config in _tiny_configs(model_type):
            try:
                config._attn_implementation = implementation
                with torch.device("meta"):
                    size = sum(p.numel() for p in getattr(transformers, name)(config).parameters())
                if size > _LARGEST:
                    raise ValueError(f"{size / 1e6:.0f} M parameters")
                torch.manual_seed(0)
                model = getattr(transformers, name)(config).float().eval()
                second_document_moves(model)
                return model
            except Exception as e:
                error = e
    except Exception as e:
        error = error or e
    raise error


def measure(name, model_type):
    """{"sdpa": "clean" | why not, "eager": ...}; with the check itself and with a test that does not use it."""
    from unsloth._packed_rows import _is_hybrid_linear_attention_model, _packed_rows_verdict
    from unsloth.utils.packing import packing_boundary_blocker, splits_rows_per_document

    out = {}
    for implementation in ("sdpa", "eager"):
        try:
            model = tiny_model(name, model_type, implementation)
        except Exception as e:
            out[implementation] = f"no tiny copy: {type(e).__name__}: {str(e)[:120]}"
            continue
        try:
            if _is_hybrid_linear_attention_model(model):
                out[implementation] = "recurrent state"
            elif packing_boundary_blocker(model, (model_type,)) is not None:
                out[implementation] = "blocked by packing_boundary_blocker"
            elif splits_rows_per_document(model):
                out[implementation] = "splits rows per document"
            else:
                verdict = _packed_rows_verdict(model, model.config)
                moved, control = second_document_moves(model)
                clean = moved <= _LIMIT * control and control > 0
                if clean and verdict == "as_is":
                    out[implementation] = "clean"
                else:
                    out[implementation] = f"check: {verdict}, moves {moved:.2g} of {control:.2g}"
        except Exception as e:
            out[implementation] = f"check raised {type(e).__name__}: {str(e)[:120]}"
        del model
        gc.collect()
    return out


def _tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = ["<pad>", "<s>", "</s>", "<unk>"]
    words = special + [f"w{i}" for i in range(len(special), VOCAB)]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        pad_token = "<pad>",
        bos_token = "<s>",
        eos_token = "</s>",
        unk_token = "<unk>",
    )


def _pretend_a_gpu():
    """Unsloth changes the models of a GPU run only (gpt-oss!), so a host without one has to look like it has one."""
    import importlib.util
    import torch
    from torch.utils import _device

    if torch.cuda.is_available():
        return None
    os.environ["UNSLOTH_DISABLE_CPU_FALLBACK"] = "1"
    # Remembers torch.zeros and the like before they are wrapped, else `with torch.device("meta")` misses them.
    _device._device_constructors()
    path = Path(__file__).resolve().parents[1] / "tests" / "_zoo_aggressive_cuda_spoof.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.apply()
    from unsloth import device_type

    real = device_type.get_current_device
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("unsloth."):
            if getattr(module, "get_current_device", None) is real:
                module.get_current_device = lambda: "cpu"
    return {"": "cpu"}


def measure_loaded(
    name,
    model_type,
    device_map = None,
):
    """The class as FastLanguageModel hands it out, in train mode."""
    import torch
    from unsloth import FastLanguageModel
    from unsloth._packed_rows import _packed_rows_verdict

    def answer(**options):
        with tempfile.TemporaryDirectory() as folder:
            folder = os.path.join(folder, f"tiny-{model_type.replace('_', '-')}")
            tiny_model(name, model_type, "eager").save_pretrained(folder)
            _tiny_tokenizer().save_pretrained(folder)
            if device_map is not None:
                options["device_map"] = device_map
            model, _ = FastLanguageModel.from_pretrained(
                folder,
                max_seq_length = 256,
                dtype = torch.float32,
                load_in_4bit = False,
                use_gradient_checkpointing = False,  # some old classes refuse it
                **options,
            )
        model.train()
        attention = [m for m in model.modules() if type(m).__name__.endswith("Attention")]
        if attention:
            forward = inspect.unwrap(type(attention[0]).forward)
            print(f"{name} attention: {forward.__module__}", flush = True)
        verdict = _packed_rows_verdict(model, model.config)
        moved, control = second_document_moves(model)
        if verdict == "as_is" and moved <= _LIMIT * control and control > 0:
            return "clean"
        return f"loaded by Unsloth: {verdict}, moves {moved:.2g} of {control:.2g}"

    try:
        try:
            return answer()
        except ValueError as e:
            if device_map is None or "cannot be run on CPU with flex" not in str(e):
                raise
            return answer(attn_implementation = "eager")
    except Exception as e:
        return f"loaded by Unsloth: {type(e).__name__}: {' '.join(str(e).split())[:200]}"


def _loaded_alone(name):
    command = [sys.executable, __file__, "loaded", "-", "--only", name]
    try:
        run = subprocess.run(command, capture_output = True, text = True, timeout = 600)
    except subprocess.TimeoutExpired:
        return "loaded by Unsloth: no answer after 600 s"
    answer = [line for line in run.stdout.splitlines() if line.startswith(f"{name}: ")]
    if run.returncode == 0 and answer:
        return answer[-1][len(name) + 2 :]
    return f"loaded by Unsloth: stopped, {(run.stderr.strip().splitlines() or ['no output'])[-1][:200]}"


def is_clean(result):
    no_sdpa = "does not support an attention implementation" in result["sdpa"]
    stock = result["eager"] == "clean" and (result["sdpa"] == "clean" or no_sdpa)
    return stock and result.get("loaded") == "clean"


def write(paths, target = TARGET):
    old = {}
    if target.exists():
        exec(target.read_text(encoding = "utf-8"), old)
    apart, versions = set(old.get("ROWS_KEPT_APART", ())), set(old.get("MEASURED_WITH", ()))
    other = dict(old.get("NOT_LISTED", {}))
    for path in paths:
        data = json.loads(Path(path).read_text(encoding = "utf-8"))
        versions.add(data["transformers"])
        for name, result in data["classes"].items():
            if is_clean(result):
                if name not in other:
                    apart.add(name)
            else:
                apart.discard(name)
                loaded = result.get("loaded", "not measured as Unsloth loads it")
                stock = [v for v in (result["eager"], result["sdpa"]) if v != "clean"]
                why = stock[0] if stock and not is_clean({**result, "loaded": "clean"}) else loaded
                other[name] = " ".join(why.split())[:90]
    lines = [
        "# SPDX-License-Identifier: AGPL-3.0-only",
        "# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.",
        "",
        '"""Written by scripts/measure_packed_rows.py: do not edit. Which causal LM classes of Transformers keep packed',
        'documents apart, with sdpa and eager attention and as Unsloth loads them, on tiny random copies."""',
        "",
        "MEASURED_WITH = " + json.dumps(sorted(versions)),
        "",
        "ROWS_KEPT_APART = frozenset(",
        "    {",
        *(f"        {json.dumps(name)}," for name in sorted(apart)),
        "    }",
        ")",
        "",
        "# Never packed when the check cannot run, and why.",
        "NOT_LISTED = {",
        *(f"    {json.dumps(name)}: {json.dumps(why)}," for name, why in sorted(other.items())),
        "}",
    ]
    target.write_text("\n".join(lines) + "\n", encoding = "utf-8", newline = "\n")
    print(f"{target}: {len(apart)} classes keep rows apart, {len(other)} do not or are unknown")


def main():
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    commands = parser.add_subparsers(dest = "command", required = True)
    for command in ("measure", "loaded"):
        run = commands.add_parser(command)
        run.add_argument("out")
        run.add_argument("--shard", default = "0/1")
        if command == "loaded":
            run.add_argument("--only", nargs = "+", help = "these classes, answers to stdout alone")
            run.add_argument("--alone", action = "store_true", help = "a process for every class")
    commands.add_parser("write").add_argument("results", nargs = "+")
    args = parser.parse_args()
    if args.command == "write":
        return write(args.results)
    if args.command == "loaded":
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        os.environ.setdefault("UNSLOTH_BLOCK_COMPILE", "0")  # minutes per class
        device_map = None if args.alone else _pretend_a_gpu()
    import unsloth  # noqa: F401
    import transformers

    types = causal_lm_classes()
    if args.command == "loaded" and args.only:
        for name in args.only:
            print(f"{name}: {measure_loaded(name, types[name], device_map)}", flush = True)
        return
    index, count = map(int, args.shard.split("/"))
    out = Path(args.out)
    data = {"transformers": transformers.__version__, "classes": {}}
    if args.command == "loaded":
        data = json.loads(out.read_text(encoding = "utf-8"))
        if data["transformers"] != transformers.__version__:
            raise SystemExit(f"{out} was measured with Transformers {data['transformers']}")
    for name, model_type in sorted(types.items())[index::count]:
        if args.command == "measure":
            data["classes"][name] = measure(name, model_type)
        elif is_clean({**data["classes"][name], "loaded": "clean"}):
            data["classes"][name]["loaded"] = (
                _loaded_alone(name) if args.alone else measure_loaded(name, model_type, device_map)
            )
        else:
            continue
        print(name, data["classes"][name], flush = True)
        out.write_text(json.dumps(data, indent = 1), encoding = "utf-8", newline = "\n")


if __name__ == "__main__":
    main()
