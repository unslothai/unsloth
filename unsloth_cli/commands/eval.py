# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import functools
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Tuple

import typer

_HUB_REPO_RE = re.compile(r"[\w.\-]+/[\w.\-]+")
_TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "tokenizer.model")
_DATASET_SUFFIXES = {".jsonl", ".json", ".csv"}
_YAML_SUFFIXES = {".yaml", ".yml"}


@contextlib.contextmanager
def _silence(log: Optional[Path] = None):
    """Send fd 1/2 to devnull or `log` (lm-eval/transformers progress bars); yield a Console on the real stdout."""
    from rich.console import Console

    sys.stdout.flush()
    sys.stderr.flush()
    # keep the entry point's UTF-8 reconfigure (Windows legacy code pages); fdopen would reset it
    real = os.fdopen(
        os.dup(1),
        "w",
        closefd = True,
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8",
        errors = "replace",
    )
    saved_out, saved_err = os.dup(1), os.dup(2)
    devnull_fd = (
        os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        if log
        else os.open(os.devnull, os.O_WRONLY)
    )
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        yield Console(file = real)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        for fd in (saved_out, saved_err, devnull_fd):
            os.close(fd)
        real.close()


def _is_hub_id(model: str) -> bool:
    return not Path(model).exists() and bool(_HUB_REPO_RE.fullmatch(model))


def resolve_base_model(model: str) -> Optional[str]:
    """base_model_name_or_path of a LoRA adapter (local dir or Hub repo), else None."""
    path = Path(model)
    config = path / "adapter_config.json"
    if not path.is_dir():
        if not _is_hub_id(model):
            return None
        try:
            from huggingface_hub import hf_hub_download
            config = Path(hf_hub_download(model, "adapter_config.json"))
        except Exception:
            return None
    try:
        data = json.loads(config.read_text(encoding = "utf-8"))
    except (ValueError, OSError):
        return None
    return data.get("base_model_name_or_path") if isinstance(data, dict) else None


_WINDOWS = os.name == "nt"
_LOCAL_SHARE_HOSTS = ("", ".", "?", "localhost", "127.0.0.1", "wsl$", "wsl.localhost")


def _is_network_share(path: str) -> bool:
    """Same rule as unsloth_zoo.vision_utils._is_network_share, kept import-free."""
    if not _WINDOWS or not isinstance(path, str):
        return False
    p = path.replace("\\", "/")
    if p[:5].lower() == "file:":
        p = p[5:]
    if p[:8].upper() == "//?/UNC/":
        p = "//" + p[8:]
    elif p.startswith(("//?/", "//./")):
        return re.match(r"([A-Za-z]:|Volume\{[0-9A-Fa-f-]+\})(/|$)", p[4:]) is None
    return p.startswith("//") and p[2:].split("/", 1)[0].lower() not in _LOCAL_SHARE_HOSTS


def _refuse_network_share_adapter_base(model: str, base: Optional[str]) -> None:
    """A Hub repo chooses this base model; never let it reach a network share."""
    if base and not Path(model).is_dir() and _is_network_share(base):
        _fail(
            f"The adapter {model} names a base model on a network share ({base!r}). Refusing to "
            "load it: download the base model and pass it with --base-model."
        )


def _keep_onednn_off_broken_amx() -> None:
    """Load by path: importing unsloth here would change the hf-backend evaluation."""
    path = Path(__file__).resolve().parents[2] / "unsloth" / "_onednn_amx_env.py"
    if sys.platform != "win32" or not path.is_file():
        return
    spec = spec_from_file_location("_unsloth_onednn_amx_env", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install()


def _guard_peft_bin_on_old_torch() -> None:
    """PEFT loads adapter_model.bin with weights_only=True, which can still run code on torch < 2.6."""
    try:
        import torch
        from packaging.version import Version

        if Version(torch.__version__.split("+")[0]) >= Version("2.6"):
            return
        import peft.utils.save_and_load as peft_save_and_load
    except Exception:
        return
    torch_load = getattr(peft_save_and_load, "torch_load", None)
    if torch_load is None or getattr(torch_load, "_unsloth_old_torch_guard", False):
        return
    version = torch.__version__

    def _guarded(f, *args, **kwargs):
        raise RuntimeError(
            f"Refusing to load `{os.path.basename(str(f))}` with torch {version}: torch < 2.6 can run "
            "code hidden in .bin files even with weights_only=True. Upgrade to "
            "torch >= 2.6, or use an adapter saved as adapter_model.safetensors."
        )

    _guarded._unsloth_old_torch_guard = True
    peft_save_and_load.torch_load = _guarded


def _is_studio_output(path: Path) -> bool:
    # same scope as Studio Chat: downloads and merged exports keep the 4-bit default
    try:
        from unsloth_cli._inference import ensure_studio_backend_path

        ensure_studio_backend_path(seed_cache_env = False)
        from utils.paths import outputs_root, studio_root

        accounts = studio_root() / "accounts"
        roots = [outputs_root()]
        if accounts.is_dir():
            roots += [account / "outputs" for account in accounts.iterdir()]
        resolved = path.resolve()
        return any(resolved.is_relative_to(root.resolve()) for root in roots)
    except Exception:
        return False


def _read_config(file: Path) -> Optional[dict]:
    try:
        config = json.loads(file.read_text(encoding = "utf-8-sig"))
    except (ValueError, OSError):
        return None
    return config if isinstance(config, dict) else None


def _trained_in_4bit(model: str) -> bool:
    path = Path(model).absolute()
    is_adapter = (path / "adapter_config.json").is_file()
    config = _read_config(path / ("adapter_config.json" if is_adapter else "config.json"))
    if config is None:
        return True
    if not is_adapter:
        return "quantization_config" in config or not _is_studio_output(path)
    if "unsloth_training_method" not in config and path.name.startswith("checkpoint-"):
        # Studio records the precision on the finished run, not on its checkpoint-N folders
        config = _read_config(path.parent / "adapter_config.json") or config
    recorded = config.get("unsloth_load_in_4bit")
    if isinstance(recorded, bool):
        return recorded
    return config.get("unsloth_training_method") != "lora"


def _trained_base_kwargs(model: str) -> dict:
    """from_pretrained kwargs of the low-bit base a Studio LoRA was trained on, else {}; on Mac/CPU Core reads "nvfp4" as plain 4-bit."""
    if not (Path(model) / "adapter_config.json").is_file():
        return {}
    from unsloth_cli._inference import ensure_studio_backend_path

    ensure_studio_backend_path(seed_cache_env = False)
    from types import SimpleNamespace
    from core.training.low_precision import base_precision_for_chat, base_precision_load_kwargs

    adapter = SimpleNamespace(is_lora = True, path = Path(model).absolute())
    precision = base_precision_for_chat(adapter, load_in_4bit = True)
    return (base_precision_load_kwargs(precision) if precision else None) or {}


def _has_tokenizer_files(model: str) -> bool:
    path = Path(model)
    if path.is_dir():
        return any((path / name).exists() for name in _TOKENIZER_FILES)
    if not _is_hub_id(model):
        return False
    try:
        from huggingface_hub import list_repo_files
        files = set(list_repo_files(model))
    except Exception:
        return False
    return any(name in files for name in _TOKENIZER_FILES)


def _hf_device_error(device: str) -> Optional[str]:
    # HFLM silently falls back to its default device on any string outside its device_list
    match = re.fullmatch(r"(cpu|cuda|mps|npu|xpu|hpu)(?::(0|[1-9]\d*))?", device)
    kind, index = (match.group(1), match.group(2)) if match else (None, None)
    if (
        kind is None
        or (kind == "cpu" and index is not None)
        or (kind == "mps" and index not in (None, "0"))
        or (kind in ("npu", "xpu", "hpu") and index is None)
    ):
        return (
            f"invalid --device '{device}': use 'cpu', 'cuda[:<index>]', 'mps', "
            "or '<npu|xpu|hpu>:<index>'."
        )
    if kind == "cpu":
        return None
    import torch

    backend = getattr(torch.backends, "mps", None) if kind == "mps" else getattr(torch, kind, None)
    try:
        available = bool(backend is not None and backend.is_available())
    except Exception:
        available = False
    if not available:
        return f"--device {device} requested but {kind.upper()} is not available."
    if index is not None and kind != "mps":
        try:
            count = int(backend.device_count())
        except Exception:
            count = 0
        if int(index) >= count:
            return f"--device {device} requested but only {count} {kind.upper()} device(s) are available."
    return None


def _four_bit_runs_here() -> bool:
    from studio.backend.utils.bnb_stand_in import low_bit_support
    return low_bit_support().four_bit


def _hflm_4bit(HFLM):
    # transformers 5 removed from_pretrained(load_in_4bit=...), which HFLM forwards verbatim
    class _HFLM4bit(HFLM):
        def _create_model(
            self,
            *args,
            quantization_config = None,
            load_in_4bit = False,
            **kwargs,
        ):
            if load_in_4bit and quantization_config is None:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(load_in_4bit = True)
            return super()._create_model(*args, quantization_config = quantization_config, **kwargs)

    return _HFLM4bit


# vLLM's accepted max_lora_rank values (vllm/config/lora.py MaxLoRARanks)
_VLLM_LORA_RANKS = (16, 32, 64, 128, 256, 320, 512)
_BNB_SUFFIX_RE = re.compile(r"(-unsloth)?-bnb-4bit$")


def _vllm_error() -> Optional[str]:
    if sys.platform == "darwin":
        return "--backend vllm needs an NVIDIA or AMD GPU. On a Mac use --backend hf."
    if find_spec("vllm") is None:
        return (
            "--backend vllm needs vllm (`pip install vllm`). "
            "Use --backend unsloth to evaluate without it."
        )
    try:
        lm_eval_version = version("lm_eval")
    except PackageNotFoundError:
        lm_eval_version = None
    # older lm-eval's vllm wrapper breaks on current vLLM (imports ray, passes the removed swap_space)
    installed = tuple(int(n) for n in re.findall(r"\d+", lm_eval_version or "")[:3])
    if installed and installed < (0, 4, 12):
        return (
            f"--backend vllm needs lm-eval 0.4.12 or newer, but {lm_eval_version} is installed. "
            "Upgrade it with `pip install -U lm-eval`."
        )
    # as vLLM does on import: the default probe initialises CUDA, which its forked engine cannot reuse
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
    import torch

    if not torch.cuda.is_available():
        return (
            "--backend vllm needs an NVIDIA or AMD GPU, but none is visible. "
            "Use --backend hf to evaluate on CPU."
        )
    return None


def _vllm_base(model: str) -> str:
    # vLLM has no bitsandbytes loader
    stripped = _BNB_SUFFIX_RE.sub("", model)
    if stripped != model and model.lower().startswith("unsloth/"):
        typer.echo(f"Note: vLLM cannot load '{model}', using its 16-bit repo '{stripped}'.")
        return stripped
    return model


def _local_adapter(model: str) -> str:
    if Path(model).is_dir():
        return str(Path(model).resolve())
    from huggingface_hub import snapshot_download
    return snapshot_download(model)


def _adapter_header(adapter_dir: str) -> dict:
    """The adapter_model.safetensors header (names, shapes; no tensor reads), {} if unreadable."""
    file = Path(adapter_dir) / "adapter_model.safetensors"
    try:
        with open(file, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    except (OSError, ValueError):
        return {}
    return header if isinstance(header, dict) else {}


def _adapter_rank(adapter_dir: str) -> int:
    config = _read_config(Path(adapter_dir) / "adapter_config.json") or {}
    r = config.get("r")
    patterns = config.get("rank_pattern") or {}
    if not isinstance(patterns, dict):
        patterns = {}
    names = _adapter_module_names(adapter_dir)
    if names:
        # Fused-expert A stacks have E * r rows, so shapes are not read as rank.
        ranks = [_pattern_value(patterns, name, r) for name in names]
    else:
        # Without a readable header, keep every pattern that may match an adapted module.
        targets = config.get("target_modules")
        targets = [t for t in targets if isinstance(t, str)] if isinstance(targets, list) else None
        ranks = [
            rank
            for key, rank in patterns.items()
            if targets is None
            or re.escape(key) != key.replace(".", r"\.")
            or any(_pattern_value({key: rank}, t, None) is not None for t in targets)
            or key.rsplit(".", 1)[-1] in {t.rsplit(".", 1)[-1] for t in targets}
        ]
    ranks.append(r)
    return max((x for x in ranks if isinstance(x, int) and not isinstance(x, bool)), default = 0)


def _adapter_module_names(adapter_dir: str) -> List[str]:
    """LoRA module names from the adapter_model.safetensors header (no tensor reads)."""
    header = _adapter_header(adapter_dir)
    names = set()
    for key in header:
        name, sep, _ = key.partition(".lora_")
        if sep:
            prefix = "base_model.model."
            names.add(name[len(prefix) :] if name.startswith(prefix) else name)
    return sorted(names)


def _pattern_value(patterns: dict, module: str, default):
    # PEFT get_pattern_key: first key matching the module name as a dotted suffix (regex allowed)
    for key in patterns:
        try:
            if re.match(rf"(.*\.)?({key})$", module):
                return patterns[key]
        except re.error:
            continue
    return default


def _vllm_scales_lora_per_module() -> bool:
    try:
        installed = tuple(int(n) for n in re.findall(r"\d+", version("vllm") or "")[:2])
    except PackageNotFoundError:
        return False
    return installed >= (0, 32)


def _mixed_lora_scale(adapter_dir: str) -> bool:
    """vLLM before 0.32 applies one lora_alpha / r scale to every module."""
    config = _read_config(Path(adapter_dir) / "adapter_config.json") or {}
    ranks, alphas = config.get("rank_pattern") or {}, config.get("alpha_pattern") or {}
    if not isinstance(ranks, dict) or not isinstance(alphas, dict):
        return False
    if not ranks and not alphas:
        return False
    norm = math.sqrt if config.get("use_rslora") else float

    def scale(rank, alpha):
        ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (rank, alpha))
        return alpha / norm(rank) if ok and rank > 0 else None

    default = scale(config.get("r"), config.get("lora_alpha"))
    if default is None:
        return False
    modules = _adapter_module_names(adapter_dir) or list(dict.fromkeys([*ranks, *alphas]))
    for name in modules:
        module = scale(
            _pattern_value(ranks, name, config["r"]),
            _pattern_value(alphas, name, config["lora_alpha"]),
        )
        if module is not None and not math.isclose(module, default):
            return True
    return False


def _base_vocab_size(model: str) -> int:
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model)
    return getattr(getattr(config, "text_config", None) or config, "vocab_size", 0) or 0


@functools.cache
def _task_yaml_loader():
    import yaml

    class _TaskYamlLoader(yaml.SafeLoader):
        """safe_load that tolerates lm-eval's custom tags (!function utils.fn)."""

    _TaskYamlLoader.add_multi_constructor(
        "!", lambda loader, suffix, node: getattr(node, "value", None)
    )
    return _TaskYamlLoader


def _doc_column(key: str) -> str:
    # Jinja stringifies the value but cannot parse non-identifier keys; lm-eval reads a bare column name raw
    import keyword
    if key.isidentifier() and not keyword.iskeyword(key) and key not in ("true", "false", "none"):
        return "{{" + key + "}}"
    return key


def _gold_options(value, top = True):
    # None alternates drop, an option-less list matches its literal text; rstrip: responses are stripped
    if value is None:
        # an absent answer, not the word "None"
        return []
    if isinstance(value, list):
        options = [o for item in value if item is not None for o in _gold_options(item, False)]
        return options or ([str(value)] if top else [])
    return [str(value).rstrip()]


# the task's scorer; doc_to_target is a callable because lm-eval parses bracketed template results as lists
_TASK_MODULE = """
GOLD_OPTIONS

def doc_to_target(row):
    value = row[TARGET_KEY]
    return value if isinstance(value, list) else str(value)


def process_results(doc, results):
    # few-shot examples still show gold as written
    golds = [gold.replace("\\r\\n", "\\n") for gold in _gold_options(doc[TARGET_KEY])]
    response = results[0].replace("\\r\\n", "\\n")
    # a single-line option ends at the first newline, where a single-line dataset's stop ends it
    first_line = response.split("\\n")[0]
    for gold in golds:
        candidate = (response if "\\n" in gold else first_line).rstrip()
        if candidate == gold or candidate.lstrip() == gold:
            return {"exact_match": 1.0}
    return {"exact_match": 0.0}
"""


def _csv_text(value):
    import pyarrow as pa

    # a typed scalar survives pandas' NA pass ("NA" stays text) and keeps all-empty columns string
    return pa.scalar(value or None, type = pa.string())


def _dataset_builder(data_file: Path) -> str:
    return "json" if data_file.suffix.lower() in {".json", ".jsonl"} else "csv"


def _dataset_rows(data_file: Path, builder: Optional[str] = None) -> list:
    text = data_file.read_text(encoding = "utf-8-sig")
    if (builder or _dataset_builder(data_file)) == "csv":
        import csv
        import io

        limit = csv.field_size_limit(2**31 - 1)
        try:
            rows = list(csv.DictReader(io.StringIO(text)))
        finally:
            csv.field_size_limit(limit)
    else:
        try:
            rows = json.loads(text)
        except json.JSONDecodeError:
            rows = []
            for number, line in enumerate(text.split("\n"), 1):
                try:
                    rows += [json.loads(line)] if line.strip() else []
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"Dataset file '{data_file}' line {number} is not valid JSON: {e.msg}"
                    ) from None
    rows = rows if isinstance(rows, list) else [rows]
    return [row for row in rows if isinstance(row, dict)]


def _stop_sequence(
    data_file: Path,
    target_key: str,
    builder: Optional[str] = None,
) -> str:
    # a newline run longer than any answer holds, so multi-line answers are generated whole
    values = [row.get(target_key) for row in _dataset_rows(data_file, builder)]
    # CRLF normalised here only: the generation budget sizes raw answers
    targets = [o.replace("\r\n", "\n") for value in values for o in _gold_options(value)]
    longest = max((len(run) for t in targets for run in re.findall(r"\n+", t)), default = 0)
    return "\n" * (longest + 1)


def _completion_budget(
    data_file: Path,
    input_key: str,
    target_key: str,
    tokenizer,
    max_length: int,
    limit: Optional[float] = None,
    chat_kwargs: Optional[dict] = None,
    seq2seq: bool = False,
    builder: Optional[str] = None,
) -> int:
    # sized from zero-shot prompts: lm-eval trims few-shot context from the left, oldest shot first
    def count(text, special = False):
        return len(tokenizer.encode(text, add_special_tokens = special))

    def prompt_size(question):
        if chat_kwargs is None:
            return count(question, True)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize = False,
            add_generation_prompt = True,
            **chat_kwargs,
        )
        return count(rendered)

    rows = _dataset_rows(data_file, builder)
    if limit is not None:
        rows = rows[: math.ceil(len(rows) * limit) if limit < 1 else int(limit)]
    # headroom for an answer tokenizing differently after the prompt
    sizes = [
        (
            prompt_size("" if row.get(input_key) is None else str(row.get(input_key))),
            # a row with no answer reserves nothing
            sorted(count(o) + 16 for o in _gold_options(row.get(target_key))) or [0],
        )
        for row in rows
    ]
    longest_answer = max((answers[-1] for _, answers in sizes), default = 0)
    if seq2seq:
        return max(256, longest_answer)
    longest_prompt = shortest_need = 0
    for number, (prompt, answers) in enumerate(sizes, 1):
        # a row is scoreable while its shortest gold fits
        if prompt + answers[0] >= max_length:
            raise ValueError(
                f"Example {number} of '{data_file.name}' needs about {prompt + answers[0]} tokens "
                f"for its prompt and answer, more than --max-seq-length {max_length}. "
                "Raise --max-seq-length so the full answer can be generated."
            )
        longest_prompt = max(longest_prompt, prompt)
        shortest_need = max(shortest_need, answers[0])
    # lm-eval reserves one budget for every example and left-truncates prompts that do not fit
    if longest_prompt + shortest_need >= max_length:
        raise ValueError(
            f"'{data_file.name}' needs about {longest_prompt + shortest_need} tokens for its "
            f"longest prompt plus the longest answer it must fit, more than --max-seq-length {max_length}. "
            "Raise --max-seq-length so no prompt is cut to make room for the answers."
        )
    # lm-eval requires a non-empty context window
    return min(max(256, longest_answer), max_length - max(longest_prompt, 1))


def make_dataset_task(
    data_file: Path,
    input_key: str,
    target_key: str,
    out_dir: Path,
    name: str,
    max_gen_toks: Optional[int] = None,
    builder: Optional[str] = None,
) -> None:
    """Write an exact-match generate_until task over a .jsonl/.json/.csv file."""
    import inspect

    builder = builder or _dataset_builder(data_file)
    stop = _stop_sequence(data_file, target_key, builder)
    spec = {
        "task": name,
        "dataset_path": builder,
        "dataset_kwargs": {"data_files": str(data_file.resolve())},
        "test_split": "train",
        "fewshot_split": "train",
        "fewshot_delimiter": max(stop, "\n\n", key = len),
        "output_type": "generate_until",
        "doc_to_text": _doc_column(input_key),
        # few-shot shows CRLF golds as written, so a model may answer with CRLF runs
        "generation_kwargs": {
            "until": [stop] if stop == "\n" else [stop, stop.replace("\n", "\r\n")]
        },
        # process_results strips and compares; the filter keeps its name for the exact_match,strip key
        "filter_list": [{"name": "strip", "filter": [{"function": "take_first"}]}],
        "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
    }
    if max_gen_toks:
        spec["generation_kwargs"]["max_gen_toks"] = max_gen_toks
    import yaml

    out_dir.mkdir(parents = True, exist_ok = True)
    with tempfile.NamedTemporaryFile(
        mode = "w",
        prefix = "_target_",
        suffix = ".py",
        dir = out_dir,
        encoding = "utf-8",
        delete = False,
    ) as target:
        target.write(
            _TASK_MODULE.replace("GOLD_OPTIONS", inspect.getsource(_gold_options)).replace(
                "TARGET_KEY", repr(target_key)
            )
        )
        if builder == "csv":
            # Datasets fingerprints the converter; a stable import lets repeated runs reuse the cache.
            target.write("\nfrom unsloth_cli.commands.eval import _csv_text\n")
    module = Path(target.name).stem
    dumper = yaml.SafeDumper
    if builder == "csv":
        spec["dataset_kwargs"]["converters"] = dict.fromkeys((input_key, target_key), _csv_text)

        class CsvTaskDumper(yaml.SafeDumper):
            def ignore_aliases(self, data):
                return True

        CsvTaskDumper.add_representer(
            type(_csv_text),
            lambda dumper, fn: dumper.represent_scalar("!function", f"{module}.{fn.__name__}"),
        )
        dumper = CsvTaskDumper
    (out_dir / f"{name}.yaml").write_text(
        yaml.dump(spec, Dumper = dumper, sort_keys = False)
        + f"doc_to_target: !function {module}.doc_to_target\n"
        + f"process_results: !function {module}.process_results\n",
        encoding = "utf-8",
    )


def _yaml_task_name(path: Path) -> Tuple[str, bool]:
    """(registered name, needs its directory on the include path)."""
    import yaml

    text = path.read_text(encoding = "utf-8")
    try:
        spec = yaml.load(text, Loader = _task_yaml_loader())
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in custom task file '{path}': {e}") from e
    if not isinstance(spec, dict):
        raise ValueError(f"Custom task file '{path}' must define a YAML mapping.")
    is_group = isinstance(spec.get("task"), list)
    name = spec.get("group") if is_group else spec.get("task")
    if not name or not isinstance(name, str):
        raise ValueError(
            f"Custom task file '{path}' needs a top-level 'task:' name ('group:' for a task list)."
        )
    references_siblings = is_group or "include" in spec or "!function" in text
    if references_siblings and path.suffix.lower() == ".yml":
        raise ValueError(
            f"Custom task file '{path}' references sibling files but lm-eval only indexes "
            ".yaml files. Rename it (and the files it references) to .yaml."
        )
    return name, references_siblings


def resolve_tasks(
    tasks: str, input_key: str, target_key: str, tmp_dir: Path
) -> Tuple[List[str], List[str]]:
    """Split --tasks into lm-eval task names plus the include paths custom files need."""
    entries = [e.strip() for e in tasks.split(",") if e.strip()]
    if not entries:
        raise ValueError("No tasks provided. Pass --tasks with at least one task.")
    reserved = {
        e for e in entries if Path(e).suffix.lower() not in _DATASET_SUFFIXES | _YAML_SUFFIXES
    }
    yaml_tasks: Dict[str, Tuple[str, bool]] = {}
    for entry in entries:
        path = Path(entry)
        if path.suffix.lower() in _YAML_SUFFIXES:
            if not path.exists():
                raise FileNotFoundError(f"Custom task file not found: {entry}")
            yaml_tasks[entry] = _yaml_task_name(path)
            reserved.add(yaml_tasks[entry][0])
    names: List[str] = []
    include_paths: List[str] = []

    def add(name: str, include: Path) -> None:
        if name in names:
            raise ValueError(f"Duplicate task '{name}' in --tasks.")
        names.append(name)
        if str(include) not in include_paths:
            include_paths.append(str(include))

    for entry in entries:
        path = Path(entry)
        suffix = path.suffix.lower()
        if suffix in _YAML_SUFFIXES:
            name, needs_dir = yaml_tasks[entry]
            if needs_dir:
                add(name, path.resolve().parent)
            else:
                # copied alone so an unrelated broken yaml beside it cannot break lm-eval's index
                custom_dir = (tmp_dir / "custom").resolve()
                custom_dir.mkdir(parents = True, exist_ok = True)
                # lm-eval indexes by content, so a fixed file name keeps a task name like "../x" inside custom_dir.
                shutil.copy2(path, custom_dir / f"task_{len(names)}.yaml")
                add(name, custom_dir)
        elif suffix in _DATASET_SUFFIXES:
            if not path.exists():
                raise FileNotFoundError(f"Dataset file not found: {entry}")
            # An include-path task overrides a registered one of the same name, so avoid names requested alongside (gsm8k,./gsm8k.jsonl).
            name, counter = path.stem, 2
            while name in names or name in reserved:
                name, counter = f"{path.stem}_{counter}", counter + 1
            if name != path.stem:
                typer.echo(f"Note: running dataset '{path.name}' as task '{name}'.")
            gen_dir = (tmp_dir / "generated").resolve()
            make_dataset_task(path, input_key, target_key, gen_dir, name)
            add(name, gen_dir)
        else:
            if entry in names:
                raise ValueError(f"Duplicate task '{entry}' in --tasks.")
            names.append(entry)
    return names, include_paths


def _expand_tasks(task_manager, names: List[str]) -> List[str]:
    """Expand globs (mmlu_*) like lm-eval's CLI and reject unknown names."""
    known = set(getattr(task_manager, "all_tasks", None) or [])
    if not known:
        return names
    expanded: List[str] = []
    for name in names:
        if any(ch in name for ch in "*?["):
            matches = task_manager.match_tasks([name])
            if not matches:
                raise ValueError(f"no tasks match pattern '{name}'.")
            expanded.extend(m for m in matches if m not in expanded)
        elif name not in known:
            raise ValueError(
                f"unknown task '{name}'. Pass a built-in task name, a .yaml task file, "
                "or a .jsonl/.csv dataset."
            )
        elif name not in expanded:
            expanded.append(name)
    return expanded


def _metric_number(value):
    # numpy float32/int64 are not int/float subclasses: unwrap scalars via item()
    if not isinstance(value, (int, float)) and callable(getattr(value, "item", None)):
        try:
            value = value.item()
        except Exception:
            return None
    return value if isinstance(value, (int, float)) else None


def _json_default(value):
    try:
        return value.tolist()
    except Exception:
        return str(value)


def _metric_rows(results: dict) -> Dict[Tuple[str, str], Tuple[float, Optional[float]]]:
    rows = dict(results.get("results") or {})
    for task, metrics in (results.get("groups") or {}).items():
        rows.setdefault(task, metrics)
    out: Dict[Tuple[str, str], Tuple[float, Optional[float]]] = {}
    for task, metrics in rows.items():
        for key, raw_value in metrics.items():
            value = _metric_number(raw_value)
            if key == "alias" or "_stderr" in key or value is None:
                continue
            metric, _, flt = key.partition(",")
            stderr = _metric_number(
                metrics.get(f"{metric}_stderr,{flt}" if flt else f"{metric}_stderr")
            )
            out[(task, key)] = (value, stderr)
    return out


def _render_results(results: dict) -> None:
    from rich.console import Console
    from rich.table import Table

    table = Table(title = "Evaluation results")
    table.add_column("Task", style = "cyan")
    table.add_column("Metric")
    table.add_column("Value", justify = "right")
    table.add_column("± stderr", justify = "right")
    for (task, key), (value, stderr) in _metric_rows(results).items():
        table.add_row(task, key, f"{value:.4f}", f"{stderr:.4f}" if stderr is not None else "—")
    Console().print(table)


_COMPARISON_COLUMNS = (
    "task",
    "metric",
    "base",
    "base_stderr",
    "fine_tuned",
    "fine_tuned_stderr",
    "delta",
)


def compare_results(base: dict, tuned: dict) -> List[dict]:
    base_rows, tuned_rows = _metric_rows(base), _metric_rows(tuned)
    rows = []
    for task, metric in tuned_rows | base_rows:
        if metric == "sample_len":
            continue
        b, b_err = base_rows.get((task, metric), (None, None))
        t, t_err = tuned_rows.get((task, metric), (None, None))
        rows.append(
            {
                "task": task,
                "metric": metric,
                "base": b,
                "base_stderr": b_err,
                "fine_tuned": t,
                "fine_tuned_stderr": t_err,
                "delta": t - b if t is not None and b is not None else None,
            }
        )
    return rows


def _render_comparison(rows: List[dict], directions: dict) -> None:
    from rich.console import Console
    from rich.table import Table

    def fmt(value, signed = False):
        return "—" if value is None else (f"{value:+.4f}" if signed else f"{value:.4f}")

    table = Table(title = "Base vs fine-tuned")
    table.add_column("Task", style = "cyan")
    table.add_column("Metric")
    table.add_column("Base", justify = "right")
    table.add_column("Fine-tuned", justify = "right")
    table.add_column("Delta", justify = "right")
    for row in rows:
        delta = row["delta"]
        higher = (directions.get(row["task"]) or {}).get(row["metric"].partition(",")[0])
        style = None
        if delta and higher is not None:
            style = "green" if (delta > 0) == higher else "red"
        table.add_row(
            row["task"],
            row["metric"],
            fmt(row["base"]),
            fmt(row["fine_tuned"]),
            fmt(delta, signed = True),
            style = style,
        )
    Console().print(table)


def _write_comparison(rows: List[dict], output_dir: Path) -> Tuple[Path, Path]:
    import csv

    json_path, csv_path = output_dir / "comparison.json", output_dir / "comparison.csv"
    json_path.write_text(json.dumps(rows, indent = 2), encoding = "utf-8")
    with csv_path.open("w", newline = "", encoding = "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames = _COMPARISON_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def _run_dir_name(model: str) -> str:
    # Mirrors utils.paths.default_run_dir_name, which cannot be imported here: the Studio backend fails on Python 3.9.
    raw = model.strip()
    is_path = (
        "\\" in raw or raw.startswith(("/", "~", ".")) or os.path.isabs(raw) or raw[1:2] == ":"
    )
    base = PureWindowsPath(raw).name if is_path else raw.replace("/", "_")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:200].strip("._-") or "model"


def _backend_tokenizer(eval_kwargs: dict):
    model = eval_kwargs["model"]
    if not isinstance(model, str):
        return getattr(model, "tokenizer", None)
    if model == "vllm":
        # vLLM may pick Mistral's own tokenizer, which cannot re-encode a rendered template's control tokens
        from lm_eval.models.vllm_causallms import get_tokenizer as load
    else:
        from transformers import AutoTokenizer
        load = functools.partial(AutoTokenizer.from_pretrained, trust_remote_code = False)
    args = eval_kwargs["model_args"]
    with _silence():
        return load(args.get("tokenizer") or args["pretrained"])


def _is_seq2seq(eval_kwargs: dict) -> bool:
    model = eval_kwargs["model"]
    if model == "vllm":
        return False
    if isinstance(model, str):
        from transformers import AutoConfig
        with _silence():
            config = AutoConfig.from_pretrained(
                eval_kwargs["model_args"]["pretrained"], trust_remote_code = False
            )
    else:
        # lm-eval 0.4.4's HFLM has no .backend
        config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    if model_type is None:
        return False
    from transformers.models.auto.modeling_auto import MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES

    return model_type in MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES


def _thinking_off(model_cls) -> dict:
    # Qwen3-style templates otherwise open a <think> block, which the dataset task's newline stop cuts mid-thought
    import inspect
    return (
        {"enable_thinking": False}
        if "enable_thinking" in inspect.signature(model_cls).parameters
        else {}
    )


def _fail(message: str, code: int = 2):
    typer.echo(f"Error: {message}", err = True)
    raise typer.Exit(code = code)


def evaluate(
    model: str = typer.Argument(
        ..., help = "Path to a checkpoint/adapter directory or a HuggingFace model id."
    ),
    tasks: str = typer.Option(
        ...,
        "--tasks",
        "-t",
        help = "Comma-separated built-in task names (e.g. mmlu,gsm8k), or a path to a "
        "custom .yaml task or a .jsonl/.csv dataset.",
    ),
    base_model: Optional[str] = typer.Option(
        None,
        "--base-model",
        help = "Base model for a LoRA adapter. Auto-detected from adapter_config.json; "
        "set this to override a moved/renamed base.",
    ),
    num_fewshot: Optional[int] = typer.Option(
        None, "--num-fewshot", "-n", help = "Few-shot examples (default: per-task)."
    ),
    limit: Optional[float] = typer.Option(
        None,
        "--limit",
        help = "Cap examples per task (for quick smoke tests): a whole count, or a "
        "fraction between 0 and 1 for a proportion of each task.",
    ),
    batch_size: str = typer.Option("auto", "--batch-size", "-b", help = "Batch size, or 'auto'."),
    max_seq_length: int = typer.Option(
        2048, "--max-seq-length", help = "Max sequence length for the model."
    ),
    load_in_4bit: Optional[bool] = typer.Option(
        None,
        "--load-in-4bit/--no-load-in-4bit",
        help = "Load the model in 4-bit. Default: the precision a local checkpoint or "
        "adapter was trained in, 4-bit otherwise.",
    ),
    backend: str = typer.Option(
        "unsloth",
        "--backend",
        help = "Model backend: 'unsloth' (fast kernels; needs an NVIDIA/AMD/Intel "
        "GPU), 'hf' (plain transformers; works on CPU/MPS/Mac) or 'vllm' (fastest on "
        "generation tasks; needs vllm and an NVIDIA/AMD GPU, loads 16-bit weights). "
        "Auto-falls back to 'hf' on Apple Silicon.",
    ),
    device: Optional[str] = typer.Option(
        None,
        "--device",
        help = "Device for the hf backend (e.g. cpu, mps, cuda). Default: auto.",
    ),
    gpu_memory_utilization: Optional[float] = typer.Option(
        None,
        "--gpu-memory-utilization",
        help = "Fraction of GPU memory vLLM may use (vllm backend). Default: vLLM's own.",
    ),
    input_key: str = typer.Option(
        "question", "--input-key", help = "Prompt field for a .jsonl/.csv dataset task."
    ),
    target_key: str = typer.Option(
        "answer", "--target-key", help = "Answer field for a .jsonl/.csv dataset task."
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help = "Directory for results.json. Uses a new subfolder if it already contains a "
        "comparison. Default: a new eval_results/<model>_<time> folder per run.",
    ),
    confirm_run_unsafe_code: bool = typer.Option(
        False,
        "--confirm-run-unsafe-code",
        help = "Allow tasks that lm-eval marks unsafe (e.g. humaneval): they execute "
        "model-generated code on this machine. Off by default.",
    ),
    chat_template: Optional[bool] = typer.Option(
        None,
        "--chat-template/--no-chat-template",
        help = "Prompt through the model's chat template. Default: on when every task is a "
        ".jsonl/.json/.csv dataset, the tokenizer has a chat template and lm-eval is 0.4.10+.",
    ),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar = "HF_TOKEN", help = "HuggingFace token if needed."
    ),
    compare_base: bool = typer.Option(
        False,
        "--compare-base",
        help = "Also evaluate the adapter's base model on the same tasks and save a "
        "side-by-side comparison (comparison.json/.csv) next to results.json.",
    ),
):
    """Evaluate a checkpoint or LoRA adapter using lm-eval-harness."""
    bs = batch_size
    if batch_size != "auto":
        bs = int(batch_size) if batch_size.isdigit() else 0
        if bs <= 0:
            _fail("--batch-size must be a positive integer or 'auto'.")
    if backend not in ("unsloth", "hf", "vllm"):
        _fail(f"--backend must be 'unsloth', 'hf' or 'vllm', got '{backend}'.")
    if gpu_memory_utilization is not None and not 0 < gpu_memory_utilization <= 1:
        _fail("--gpu-memory-utilization must be between 0 and 1.")
    if num_fewshot is not None and num_fewshot < 0:
        _fail("--num-fewshot must be >= 0.")
    if limit is not None:
        # lm-eval reads < 1 as a fraction and int()s counts, so 2.5 would silently run 2
        if limit <= 0 or (limit >= 1 and not limit.is_integer()):
            _fail("--limit must be a whole count or a fraction between 0 and 1.")
        limit = int(limit) if limit >= 1 else limit
    if max_seq_length <= 0:
        _fail("--max-seq-length must be a positive integer.")
    if compare_base and backend == "vllm":
        _fail(
            "--compare-base is not supported with --backend vllm. Use --backend unsloth or hf, "
            "or run unsloth eval once on the adapter and once on its base model."
        )
    if output_dir is None:
        run_name, stamp = _run_dir_name(model), int(time.time())
    # find_spec, not import: lm_eval imports transformers, which must come after unsloth
    if "lm_eval" not in sys.modules and find_spec("lm_eval") is None:
        _fail("evaluation requires lm-eval. Install it with `pip install unsloth[eval]`.", code = 1)

    if backend == "vllm":
        if (error := _vllm_error()) is not None:
            _fail(error)
        if device is not None:
            typer.echo("Note: --backend vllm ignores --device; set CUDA_VISIBLE_DEVICES instead.")
    if backend == "unsloth":
        with _silence():
            import unsloth
        if getattr(unsloth, "DEVICE_TYPE", None) == "mlx":
            typer.echo("Note: Apple Silicon (MLX) detected, falling back to --backend hf.")
            backend = "hf"
    # only the vllm branch forwards it, and a silently dropped memory cap reads as an OOM
    if backend != "vllm" and gpu_memory_utilization is not None:
        typer.echo(f"Note: --gpu-memory-utilization applies to --backend vllm, not {backend}.")
    # a pre-loaded model makes lm-eval single-process, so every rank would run every task
    if backend in ("unsloth", "vllm") and os.environ.get("WORLD_SIZE", "1") not in ("", "1"):
        _fail(
            "multi-process launches (accelerate/torchrun) are not supported with "
            f"--backend {backend}. Use --backend hf for multi-GPU evaluation."
        )

    _keep_onednn_off_broken_amx()

    import inspect

    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    is_dataset = [
        Path(e.strip()).suffix.lower() in _DATASET_SUFFIXES for e in tasks.split(",") if e.strip()
    ]

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    effective_base = base_model or resolve_base_model(model)
    if not base_model:
        _refuse_network_share_adapter_base(model, effective_base)
    if compare_base and (not isinstance(effective_base, str) or not effective_base.strip()):
        _fail(
            "--compare-base needs a LoRA adapter (its adapter_config.json names the base "
            "model) or --base-model."
        )
    if backend == "vllm":
        if load_in_4bit:
            typer.echo("Note: --backend vllm loads 16-bit weights; --load-in-4bit has no effect.")
        load_in_4bit = False
    base_kwargs = {}
    if load_in_4bit is None:
        load_in_4bit = _trained_in_4bit(model)
        if not load_in_4bit and backend == "unsloth":
            base_kwargs = _trained_base_kwargs(model)
        if base_kwargs:
            typer.echo(
                "Note: loading the base in the low-bit format this LoRA was trained on "
                "(pass --no-load-in-4bit for 16-bit)."
            )
        elif not load_in_4bit:
            typer.echo(
                "Note: loading in 16-bit, the precision this checkpoint was trained in "
                "(pass --load-in-4bit to override)."
            )

    def score(
        model,
        effective_base = None,
        *,
        device = device,
        bs = bs,
        load_in_4bit = load_in_4bit,
        chat_template = chat_template,
    ):
        eval_kwargs = common.copy()
        thinking_off = _thinking_off(HFLM) if all(is_dataset) else {}
        if backend == "hf":
            import torch

            if device is None:
                mps = getattr(torch.backends, "mps", None)
                device = (
                    "cuda"
                    if torch.cuda.is_available()
                    else "mps"
                    if mps and mps.is_available()
                    else "cpu"
                )
            elif (device_error := _hf_device_error(device)) is not None:
                _fail(device_error)
            if bs == "auto" and not device.startswith("cuda"):
                typer.echo(
                    "Note: batch size 'auto' is slow on CPU/MPS, using 1 (override with --batch-size)."
                )
                bs = 1
            model_args = {"pretrained": model}
            if effective_base:
                model_args = {"pretrained": effective_base, "peft": model}
                _guard_peft_bin_on_old_torch()
                if _has_tokenizer_files(model):
                    model_args["tokenizer"] = model
                typer.echo(f"Evaluating adapter '{model}' on base '{effective_base}'.")
            model_args["max_length"] = max_seq_length
            model_args.update(thinking_off)
            if load_in_4bit and device.startswith("cuda"):
                if _four_bit_runs_here():
                    model_args["load_in_4bit"] = True
                else:
                    typer.echo("Note: bitsandbytes is not installed, loading in full precision.")
            if model_args.get("load_in_4bit"):
                with _silence():
                    eval_kwargs["model"] = _hflm_4bit(HFLM)(
                        **model_args, batch_size = bs, device = device
                    )
            else:
                eval_kwargs.update(model = "hf", model_args = model_args, batch_size = bs, device = device)
        elif backend == "vllm":
            model_args = {"pretrained": model, "max_model_len": max_seq_length}
            if effective_base:
                model_args["pretrained"] = _vllm_base(effective_base)
                model_args["lora_local_path"] = _local_adapter(model)
                rank = _adapter_rank(model_args["lora_local_path"])
                per_module = _vllm_scales_lora_per_module()
                if per_module:
                    # vLLM 0.32+ PEFTHelper.validate_legal checks max_lora_rank against every rank_pattern value
                    patterns = (
                        _read_config(Path(model_args["lora_local_path"]) / "adapter_config.json")
                        or {}
                    ).get("rank_pattern")
                    if isinstance(patterns, dict):
                        rank = max(
                            [rank]
                            + [
                                v
                                for v in patterns.values()
                                if isinstance(v, int) and not isinstance(v, bool)
                            ]
                        )
                merge_hint = (
                    "Use --backend unsloth or --backend hf to evaluate it, or merge it with "
                    "`unsloth export <adapter> <output_dir> --format merged-16bit` "
                    "and evaluate the merged model with --backend vllm."
                )
                if rank > _VLLM_LORA_RANKS[-1]:
                    _fail(
                        f"--backend vllm supports LoRA ranks up to {_VLLM_LORA_RANKS[-1]}, "
                        f"but this adapter was trained with rank {rank}. {merge_hint}"
                    )
                if not per_module and _mixed_lora_scale(model_args["lora_local_path"]):
                    _fail(
                        "--backend vllm before 0.32 scales every LoRA module by lora_alpha / r and "
                        "ignores rank_pattern / alpha_pattern, so this adapter would be scored with "
                        f"the wrong weights. Upgrade vLLM to 0.32 or newer. {merge_hint}"
                    )
                if rank > 16:
                    model_args["max_lora_rank"] = next(r for r in _VLLM_LORA_RANKS if r >= rank)
                if _has_tokenizer_files(model):
                    model_args["tokenizer"] = model_args["lora_local_path"]
                typer.echo(
                    f"Evaluating adapter '{model}' on base '{model_args['pretrained']}' with vLLM."
                )
            else:
                model_args["pretrained"] = _vllm_base(model)
            if gpu_memory_utilization is not None:
                model_args["gpu_memory_utilization"] = gpu_memory_utilization
            with _silence():
                from lm_eval.models.vllm_causallms import VLLM
            thinking_off = _thinking_off(VLLM) if all(is_dataset) else {}
            model_args.update(thinking_off)
            eval_kwargs.update(model = "vllm", model_args = model_args, batch_size = bs)
        else:
            from unsloth import FastLanguageModel
            from unsloth_cli._shared_prompts import share_prompts

            if load_in_4bit and not _four_bit_runs_here():
                typer.echo("Note: bitsandbytes is not installed, loading in full precision.")
                load_in_4bit = False
            load_kwargs = dict(
                max_seq_length = max_seq_length, load_in_4bit = load_in_4bit, token = hf_token or None
            )
            load_kwargs.update(base_kwargs)
            adapter_vocab = None
            if effective_base and _has_tokenizer_files(model):
                from transformers import AutoTokenizer
                adapter_vocab = len(AutoTokenizer.from_pretrained(model))
            typer.echo(
                f"Loading base model '{effective_base}' with adapter '{model}'..."
                if effective_base
                else f"Loading model: {model}"
            )
            with _silence():
                if effective_base and not base_model:
                    # Unsloth's own adapter path applies its PEFT hooks (grouped-linear LoRA, Gemma 4)
                    if adapter_vocab and adapter_vocab > _base_vocab_size(effective_base):
                        load_kwargs["resize_model_vocab"] = adapter_vocab
                    lmodel, tokenizer = FastLanguageModel.from_pretrained(
                        model_name = model, **load_kwargs
                    )
                    if compare_base:
                        source = getattr(lmodel, "_unsloth_fp8_source", None) or {}
                        if source.get("model_name") == effective_base and source.get("revision"):
                            base_kwargs["revision"] = source["revision"]
                        gguf = getattr(lmodel, "_unsloth_gguf_load_args", None)
                        if gguf:
                            base_kwargs.update(
                                gguf_file = gguf["gguf_file"], gguf_packed = gguf["gguf_packed"]
                            )
                else:
                    lmodel, tokenizer = FastLanguageModel.from_pretrained(
                        model_name = effective_base or model, **load_kwargs
                    )
                if effective_base and base_model:
                    # --base-model overrides adapter_config.json, which Unsloth's adapter path always reads
                    if adapter_vocab:
                        from transformers import AutoTokenizer
                        tokenizer = AutoTokenizer.from_pretrained(model)
                        # grow only: padded vocabularies (Qwen3) have more rows than tokens
                        if adapter_vocab > lmodel.get_input_embeddings().weight.shape[0]:
                            lmodel.resize_token_embeddings(adapter_vocab)
                    from peft import PeftModel
                    lmodel = PeftModel.from_pretrained(lmodel, model)
                FastLanguageModel.for_inference(lmodel)
                eval_kwargs["model"] = share_prompts(HFLM)(
                    pretrained = lmodel,
                    tokenizer = tokenizer,
                    batch_size = bs,
                    max_length = max_seq_length,
                    **thinking_off,
                )

        tokenizer = _backend_tokenizer(eval_kwargs) if any(is_dataset) or chat_template else None
        if chat_template is None:
            # lm-eval < 0.4.10 has no enable_thinking and doubles the BOS of templates that render one
            chat_template = (
                all(is_dataset)
                and bool(thinking_off)
                and bool(getattr(tokenizer, "chat_template", None))
            )
            if all(is_dataset) and not thinking_off:
                typer.echo(
                    "Note: dataset tasks run without the chat template on this lm-eval. "
                    "Upgrade to lm-eval 0.4.10 or newer (`pip install -U lm-eval`) to use it."
                )
            elif chat_template:
                typer.echo(
                    "Note: prompting with the model's chat template (pass --no-chat-template to turn off)."
                )
            elif any(is_dataset) and not all(is_dataset):
                typer.echo(
                    "Note: dataset tasks run without the chat template alongside other tasks. "
                    "Run them on their own to use the model's chat template, if it has one."
                )
        elif chat_template:
            # vLLM renders any HF tokenizer through its own fallback templates; its Mistral tokenizer has none
            if backend == "vllm":
                usable = hasattr(tokenizer, "chat_template")
            else:
                usable = bool(getattr(tokenizer, "chat_template", None))
            if not usable:
                _fail(
                    f"--chat-template: the tokenizer --backend {backend} loads has no chat template."
                )
        eval_kwargs["apply_chat_template"] = chat_template
        import yaml

        spec_files = sorted((tmp_dir / "generated").glob("*.yaml"))
        seq2seq = bool(spec_files) and _is_seq2seq(eval_kwargs)
        for spec_file in spec_files:
            spec = yaml.load(spec_file.read_text(encoding = "utf-8"), Loader = _task_yaml_loader())
            # the resolved path may have lost the suffix the builder was chosen from (HF cache blobs)
            data_file, builder = Path(spec["dataset_kwargs"]["data_files"]), spec["dataset_path"]
            try:
                budget = _completion_budget(
                    data_file,
                    input_key,
                    target_key,
                    tokenizer,
                    max_seq_length,
                    limit,
                    thinking_off
                    if chat_template and getattr(tokenizer, "chat_template", None)
                    else None,
                    seq2seq,
                    builder,
                )
            except ValueError as e:
                _fail(str(e))
            if budget > 256:
                typer.echo(
                    f"Note: generating up to {budget} tokens per answer for '{spec['task']}'."
                )
            make_dataset_task(
                data_file, input_key, target_key, spec_file.parent, spec["task"], budget, builder
            )

        engine_log = tmp_dir / "vllm.log" if backend == "vllm" else None
        try:
            with _silence(engine_log) as ui:
                from rich.status import Status
                if backend == "unsloth":
                    eval_kwargs["model"]._on_sharing_fallback = lambda reason: ui.print(
                        f"Note: Using lm-eval without prompt sharing ({reason}).",
                        markup = False,
                        soft_wrap = True,
                    )
                with Status(f"Evaluating {', '.join(task_names)}…", console = ui, spinner = "dots"):
                    results = lm_eval.simple_evaluate(**eval_kwargs)
        except Exception:
            # vLLM's engine runs in its own process and logs the real cause there, not in the traceback
            if engine_log is not None and engine_log.exists():
                lines = engine_log.read_text(encoding = "utf-8", errors = "replace").splitlines()
                typer.echo("\n".join(line.rsplit("\r", 1)[-1] for line in lines[-40:]), err = True)
            raise
        if results is not None:
            results.setdefault("config", {})["apply_chat_template"] = bool(chat_template)
        elif os.environ.get("RANK", "0") == "0" and os.environ.get("LOCAL_RANK", "0") == "0":
            _fail("evaluation returned no results.", code = 1)
        return results

    tmp_dir = Path(tempfile.mkdtemp(prefix = "unsloth_eval_"))
    try:
        try:
            task_names, include_paths = resolve_tasks(tasks, input_key, target_key, tmp_dir)
            tm_kwargs = {}
            # Older lm-eval can prefer a same-name built-in over a local dataset.
            if all(is_dataset) and "include_defaults" in inspect.signature(TaskManager).parameters:
                tm_kwargs["include_defaults"] = False
            task_manager = TaskManager(include_path = include_paths or None, **tm_kwargs)
            task_names = _expand_tasks(task_manager, task_names)
        except (FileNotFoundError, ValueError) as e:
            _fail(str(e))

        typer.echo(f"Running tasks: {', '.join(task_names)} (backend: {backend})")
        common = dict(
            tasks = task_names,
            num_fewshot = num_fewshot,
            limit = limit,
            task_manager = task_manager,
            log_samples = False,
        )
        if "confirm_run_unsafe_code" in inspect.signature(lm_eval.simple_evaluate).parameters:
            common["confirm_run_unsafe_code"] = confirm_run_unsafe_code
        elif confirm_run_unsafe_code:
            typer.echo(
                "Note: this lm-eval version has no unsafe-code gate; the flag has no effect."
            )

        results = score(model, effective_base)
        if results is not None:
            _render_results(results)
            if output_dir is None:
                # Avoid retrying forever if eval_results is a file on Windows.
                Path("eval_results").mkdir(exist_ok = True)
                while True:
                    output_dir = Path("eval_results") / f"{run_name}_{stamp}"
                    try:
                        output_dir.mkdir()
                        break
                    except FileExistsError:
                        stamp += 1
            else:
                output_dir.mkdir(parents = True, exist_ok = True)
                artifacts = ("base_results.json", "comparison.json", "comparison.csv")
                if any((output_dir / name).exists() for name in artifacts):
                    output_dir = Path(tempfile.mkdtemp(prefix = "run_", dir = output_dir))
                    typer.echo(f"Keeping the previous comparison. Saving this run in {output_dir}.")
            results_path = output_dir / "results.json"
            results_path.write_text(
                json.dumps(results, indent = 2, default = _json_default), encoding = "utf-8"
            )
            typer.echo(f"Saved results to: {results_path}")

        if not compare_base:
            return
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if backend == "unsloth" and not base_model and Path(effective_base).is_dir():
            # Legacy adapters can name the FP8 conversion directory, not the base Unsloth loaded.
            from unsloth._fp8_adapter import fp8_copy_source
            source = fp8_copy_source(effective_base)
            if source:
                effective_base = source["model_name"]
                _refuse_network_share_adapter_base(model, effective_base)
                if source["revision"]:
                    base_kwargs["revision"] = source["revision"]
        typer.echo(f"Evaluating base model '{effective_base}' for comparison.")
        # Nonzero ranks get no results but must participate in both evaluations.
        base_results = score(effective_base)
        if results is None or base_results is None:
            return
        base_path = output_dir / "base_results.json"
        base_path.write_text(
            json.dumps(base_results, indent = 2, default = _json_default), encoding = "utf-8"
        )
        rows = compare_results(base_results, results)
        _render_comparison(rows, results.get("higher_is_better") or {})
        json_path, csv_path = _write_comparison(rows, output_dir)
        typer.echo(f"Saved base model results to: {base_path}")
        typer.echo(f"Saved comparison to: {json_path} and {csv_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors = True)
