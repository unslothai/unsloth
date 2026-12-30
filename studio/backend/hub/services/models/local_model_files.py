# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which files in a folder are an On Device model's own. A file nothing ties to the model is never deleted with it."""

from __future__ import annotations

import json
import os
import re
import stat
import struct
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Collection, Iterable, Optional
from urllib.parse import unquote

from hub.services.models import common as model_common
from hub.services.models import local_inventory

_WEIGHTS = re.compile(
    r"\.(safetensors|gguf|bin|pt|pth|ckpt|pkl|h5|msgpack|npz|onnx|onnx_data|ot|q4nx|nemo|sft|tflite|distcp)$",
    re.IGNORECASE,
)
# The names the libraries themselves give a model's weights; any other name needs an index or to be the only one.
_LIBRARY_WEIGHTS = re.compile(
    r"(?:(?:diffusion_|open_clip_)?(?:pytorch|flax)_model(?:_fsdp)?|(?:tf|rust|open_clip|adapter)_model|model|consolidated"
    r"|weights|(?:\d+_)?adapters|pytorch_lora_weights)"
    r"(?:\.(?:safetensors|fp16|fp32|bf16|fp8|int8|int4|non_ema|ema))*(?:[-_.](?:\d+-of-\d+|\d{2,3}|\d{5}))?(?:\.\d+)?"
    r"\.(?:safetensors|bin|pt|pth|h5|msgpack|npz|ot|onnx|onnx_data|q4nx)",
    re.IGNORECASE,
)
_ADAPTER_WEIGHTS = re.compile(
    r"(?:adapter_model|(?:\d+_)?adapters|pytorch_lora_weights)\b.*", re.IGNORECASE
)
_TRAINER_STATE = re.compile(
    r"(?:optimizer|scheduler|scaler|training_args|trainer_state|rng_state|random_states|custom_checkpoint)"
    r"(?:_\d+)*\.(?:pt|pth|bin|pkl|json|safetensors)",
    re.IGNORECASE,
)
_MODEL_FILES = re.compile(
    r"(?:config(?:_sentence_transformers)?|configuration|params|modules|model_index|modular_model_index|tekken|normalizer"
    r"|(?:generation|adapter|tokenizer|processor|preprocessor|image_processor|video_processor|video_preprocessor"
    r"|feature_extractor|quant|quantize|quantization|hf_quant|model|vision|text|audio|scheduler|sentence_bert"
    r"|sentence_[a-z]+)_config|added_tokens|special_tokens_map|export_metadata|unsloth_base_precision|dtypes)\.json"
    r"|tokenizer(?:\.[a-z0-9]+)*\.(?:json|model|vocab|txt)(?:\.v\d+)?|system_prompt\.txt|.+\.tiktoken"
    r"|(?:spiece|sentencepiece(?:\.bpe)?|source|target)\.(?:model|spm)|vocab(?:-(?:src|tgt))?\.(?:json|txt)|merges\.txt"
    r"|chat_template\.(?:jinja|json|txt)|template|system|params|modelfile|recipe\.yaml|events\.out\.tfevents\..+",
    re.IGNORECASE,
)
_INDEX = re.compile(r"(.+)\.index(?:\.[a-z0-9]+)?\.json", re.IGNORECASE)
_TRAINER_REPORTS = re.compile(r"(?:all|train|eval|test)_results\.json", re.IGNORECASE)
_MODEL_FOLDERS = re.compile(
    r"checkpoint-\d+|chat_templates|speech_tokenizer|original|metal|(?:speech|vision|audio)-lora"
    r"|\d+_(?:pooling|dense|normalize|layernorm|dropout|lstm|cnn|spladepooling|weightedlayerpooling)",
    re.IGNORECASE,
)
# Exports and voices of the same model carry any file name, but only of their own kind.
_EXPORTS = {
    "onnx": re.compile(r".+\.onnx(?:[._]data(?:_\d+)?)?", re.IGNORECASE),
    "openvino": re.compile(r"openvino_.+\.(?:xml|bin|json)", re.IGNORECASE),
    "coreml": re.compile(r".+\.mlmodel|.+\.ml(?:package|modelc)/.+", re.IGNORECASE),
    "voices": re.compile(r".+\.(?:pt|bin|npy|npz|safetensors)", re.IGNORECASE),
    "speaker_embeddings": re.compile(r".+\.(?:pt|npy|npz)", re.IGNORECASE),
}
# Written by torch and DeepSpeed for a resume; every file inside is theirs.
_STATE_FOLDERS = re.compile(r"global_step\d+|(?:pytorch_model_fsdp|optimizer)_\d+", re.IGNORECASE)
_PAPERS = re.compile(
    r"(?:readme[\w.-]*?|model_card|code_of_conduct|security|(?:(?:third[-_]party|acceptable)[-_])?"
    r"(?:licen[cs]es?|notices?|copying|use_policy|usage_policy)"
    r"(?:[-_. ](?:apache|mit|bsd|gpl|cc|by|nc|sa|nd|openrail|rail|m|llama|gemma|qwen|mistral|nvidia|stability|community"
    r"|research|models?|code|weights|agreement|terms|software|commercial|non|v?\d{1,2}(?:\.\d)*))*)(?:\.(?:md|txt|rst|pdf|html))?"
    r"|\.gitattributes|\.gitignore|\.msc|\.mv|\.mdl|model\.sig",
    re.IGNORECASE,
)
# These belong to the file whose name they repeat.
_SIDECAR = re.compile(
    r"(.+)\.(?:civitai\.info|preview\.(?:png|jpe?g|webp)|cm-info\.json|sha256|incomplete)",
    re.IGNORECASE,
)
_HUB_MODEL_URL = re.compile(
    r"(?:\w+://(?:[^/\s@]*@)?|git@)(?:www\.)?(?:huggingface\.co|hf\.co|hf-mirror\.com|modelscope\.c(?:n|om))"
    r"[/:](?!datasets/|spaces/)\S+"
)
# What a file manager leaves behind; never worth keeping a folder for.
_LITTER = re.compile(r"\.ds_store|thumbs\.db|desktop\.ini|\._.*", re.IGNORECASE)
_CARD_LINK = re.compile(
    r"""(?:\]\(|(?:src|href)\s*=\s*["'])(?:https?://[^/\s]+/[^/\s]+/[^/\s]+/(?:resolve|blob|raw)/[^/\s]+/)?([^\s"')?#]+)"""
)
_SHARD = re.compile(r"[-_.]\d{3,}(?:-of-\d+)?(?=\.\w+$)")
_HF_RECORDS = (".cache", "huggingface")
# What Studio and its trainers write besides the names above. One missing here costs a needless line in a question.
_STUDIO_FILES = re.compile(
    r"\.unsloth_.+|unsloth_\w+\.(?:json|pt)|(?:drafter|ranks|q4nx_source|reap_report)\.json|\w+_config\.json|.+\.gguf"
    r"|model\.q4nx|(?:.+[-_.])?imatrix(?:[-_.]\w+)?\.(?:dat|gguf_file)"
    r"|(?:mtp_head|joint_head|ema_adapter|optimizer_state)\.safetensors|adapter_(?:config|model)\.tmp"
    r"|step-\d+-\d+\.png|(?:modeling|configuration|tokenization|processing|image_processing)_\w+\.py",
    re.IGNORECASE,
)
_STUDIO_FOLDERS = re.compile(
    r"\.tmp-checkpoint-.+|completed-checkpoints-.+|lora_adapter_before_merge.*|drafter_tmp|eagle3|dspark|ema|encoder"
    r"|gguf|(?:.+-)?q4nx|runs|samples|\d{8}-\d{6}-[0-9a-f]{6}"
)
# Every file inside is a trainer's.
_STUDIO_STATE = re.compile(r"optimizer_dcp|\.?studio[-_]early[-_]stopping.*|\.cache")
_JSON_LIMIT = 64 << 20


@dataclass(frozen = True)
class _Entry:
    path: Path
    parts: tuple[str, ...]
    # A link or junction to a folder; only the link itself could ever go.
    folder_link: bool = False

    @property
    def name(self) -> str:
        return self.parts[-1]


@dataclass
class DeletePlan:
    folder: Path
    files: list[Path] = field(default_factory = list)
    size_bytes: int = 0
    kept: list[str] = field(default_factory = list)
    refusal: Optional[str] = None
    folders: list[Path] = field(default_factory = list)


def _os_path(path: Path) -> str:
    """Windows reaches a path past 260 characters only in this spelling."""
    text = str(path)
    if os.name != "nt" or len(text) < 240 or text.startswith("\\\\?\\"):
        return text
    text = os.path.abspath(text)
    return "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text


def _size(path: Path) -> int:
    try:
        info = os.lstat(_os_path(path))
    except OSError:
        return 0
    return 0 if stat.S_ISLNK(info.st_mode) else info.st_size


def _is_link(item: os.DirEntry) -> bool:
    if item.is_symlink():
        return True
    # Windows answers this from the listing itself, junctions included.
    return os.name == "nt" and (
        item.stat(follow_symlinks = False).st_reparse_tag
        == local_inventory._IO_REPARSE_TAG_MOUNT_POINT
    )


def _walk(root: Path) -> tuple[list[_Entry], list[Path]]:
    """Follows no link and asks nothing about a single file, which a network drive would answer one by one.
    An unreadable folder raises, so nothing is deleted on half a view."""
    files: list[_Entry] = []
    folders: list[Path] = []
    stack = [(root, ())]
    while stack:
        folder, parts = stack.pop()
        with os.scandir(_os_path(folder)) as found:
            for item in found:
                path, inner = folder / item.name, (*parts, item.name)
                if _is_link(item):
                    files.append(_Entry(path, inner, os.path.isdir(item.path)))
                elif item.is_dir(follow_symlinks = False):
                    folders.append(path)
                    stack.append((path, inner))
                else:
                    files.append(_Entry(path, inner))
    return sorted(files, key = lambda e: e.parts), folders


def _read_json(path: Path) -> dict:
    try:
        if os.path.getsize(_os_path(path)) > _JSON_LIMIT:
            return {}
        with open(_os_path(path), encoding = "utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _names(entries: Iterable[_Entry] | Iterable[str], limit: int = 3) -> str:
    names = list(dict.fromkeys(e if isinstance(e, str) else "/".join(e.parts) for e in entries))
    if len(names) > limit:
        return f"{', '.join(names[:limit])} and {len(names) - limit} more"
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def _stems(name: str) -> tuple[str, str]:
    return name.lower(), os.path.splitext(name)[0].lower()


class _Folder:
    def __init__(
        self,
        root: Path,
        listed: Collection[Path],
        keeps_ggufs: bool = False,
    ) -> None:
        self.root = root
        self.keeps_ggufs = keeps_ggufs
        self.entries, self.folders = _walk(root)
        self.own: set[Path] = set()
        self._linked: Optional[set[str]] = None
        self.unclear: list[_Entry] = []
        self.litter = {
            e.path for e in self.entries if not e.folder_link and _LITTER.fullmatch(e.name)
        }
        self.papers = {e.path for e in self.entries if self._is_paper(e)}
        self.listed = {self._parts_of(path) for path in listed} - {None, ()}
        self.records = self._hub_records() | (self._git_files() if self._git_from_hub else set())
        self.has_git = any(e.parts[0] == ".git" and e.path in self.papers for e in self.entries)

    def _parts_of(self, path: Path) -> Optional[tuple[str, ...]]:
        try:
            relative = os.path.relpath(path, self.root)
        except ValueError:
            return None
        parts = Path(relative).parts
        return None if not parts or parts[0] == ".." else tuple(map(os.path.normcase, parts))

    def _is_listed(self, entry: _Entry) -> bool:
        parts = tuple(map(os.path.normcase, entry.parts))
        return any(parts[:n] in self.listed for n in range(1, len(parts) + 1))

    def _is_paper(self, entry: _Entry) -> bool:
        if entry.folder_link:
            return False
        if entry.parts[:2] == _HF_RECORDS:
            return True
        if entry.parts[0] == ".eval_results":
            return entry.name.endswith(".yaml")
        if entry.parts[0] == ".git":
            return self._git_from_hub
        return bool(_PAPERS.fullmatch(entry.name))

    @cached_property
    def _git_from_hub(self) -> bool:
        try:
            config = (self.root / ".git" / "config").read_text(encoding = "utf-8", errors = "replace")
        except OSError:
            return False
        # A second remote makes it the person's own project.
        remotes = re.findall(r"^\s*url\s*=\s*(\S+)", config, re.MULTILINE)
        return bool(remotes) and all(map(_HUB_MODEL_URL.fullmatch, remotes))

    def _hub_records(self) -> set[tuple[str, ...]]:
        """The files `hf download --local-dir` wrote here from the repo the model itself came from."""
        commits: dict[tuple[str, ...], str] = {}
        for entry in self.entries:
            if entry.parts[:3] != (*_HF_RECORDS, "download") or not entry.name.endswith(
                ".metadata"
            ):
                continue
            try:
                with open(_os_path(entry.path), encoding = "utf-8") as handle:
                    commits[(*entry.parts[3:-1], entry.name[: -len(".metadata")])] = (
                        handle.readline().strip()
                    )
            except (OSError, UnicodeError):
                continue
        source = None
        anchor = self._anchor()
        if anchor:
            source = commits.get(anchor)
        elif len(set(commits.values())) == 1 and any(
            _WEIGHTS.search(e.name) and e.parts in commits for e in self.entries
        ):
            source = next(iter(commits.values()))
        return {parts for parts, commit in commits.items() if commit == source}

    def _anchor(self) -> Optional[tuple[str, ...]]:
        """The file that says what the model is; a download without it brought something else, such as a dataset."""
        found = {e.parts for e in self.entries if len(e.parts) == 1}
        names = (
            "model_index.json",
            "modular_model_index.json",
            "adapter_config.json",
            "config.json",
        )
        return next(((name,) for name in names if (name,) in found), None)

    def _git_files(self) -> set[tuple[str, ...]]:
        """The tracked files of a clone, from versions 2 and 3 of git's index; version 4 is not read."""
        try:
            data = (self.root / ".git" / "index").read_bytes()
        except OSError:
            return set()
        version, count = struct.unpack(">II", data[4:12]) if len(data) >= 12 else (0, 0)
        if data[:4] != b"DIRC" or version not in (2, 3):
            return set()
        names, at = set(), 12
        for _ in range(count):
            flags = int.from_bytes(data[at + 60 : at + 62], "big")
            start = at + (64 if flags & 0x4000 else 62)
            end = data.find(b"\0", start)
            if end < 0:
                return set()
            names.add(tuple(data[start:end].decode("utf-8", "replace").split("/")))
            # Entries are padded with 1 to 8 zero bytes to a multiple of 8.
            at += (end - at + 8) & ~7
        return names if (self._anchor() or ()) in names | {()} else set()

    # GGUF ------------------------------------------------------------------------------------------------------------

    def take_ggufs(self) -> None:
        from hub.utils import gguf

        found = [
            e
            for e in self.entries
            if e.name.lower().endswith(".gguf")
            and not e.folder_link
            and e.path not in self.litter
            and not self._is_listed(e)
            and not local_inventory._is_image_lora_file(e.path)
        ]
        main = [e for e in found if model_common._is_main_gguf_filename("/".join(e.parts))]
        here = [e for e in main if len(e.parts) == 1]
        models = [e for e in here or main if not self._is_encoder(e, here or main)]
        # Q4_0_4_8 is a size of the same model, though the family keeps its tail.
        families = {
            re.sub(r"[-_.]*\d_\d$", "", gguf.gguf_checkpoint_family(e.name) or e.name)
            for e in models
        }
        if len(families) > 1 and local_inventory._holds_several_models(
            [e.path for e in models], self.root
        ):
            self.unclear += models
            return
        if here:
            # A quant folder beside the files, or another model's folder.
            for folder in sorted({e.parts[0] for e in main if len(e.parts) > 1}):
                inside = [e for e in main if len(e.parts) > 1 and e.parts[0] == folder]
                if gguf.should_group_local_gguf_files([e.name for e in (*models, *inside)]):
                    models += inside
        folders = {e.parts[:-1] for e in models} | {()}
        self.own |= {e.path for e in models}
        # Projector, drafter and importance matrix beside the weights.
        self.own |= {
            e.path
            for e in found
            if e not in main and (e.parts[:-1] in folders or e.parts[0].lower() == "mtp")
        }
        self.own |= {
            e.path
            for e in self.entries
            if e.parts[:-1] in folders and model_common._is_imatrix_filename(e.name)
        }
        self.own |= {e.path for e in main if e.parts in self.records}

    def _is_encoder(self, entry: _Entry, main: list[_Entry]) -> bool:
        """A text encoder or VAE beside an image or video model; other models may use it too."""
        from hub.services.models import catalog_classification as catalog

        if len(main) < 2:
            return False
        media = catalog._LOADABLE_MEDIA_GGUF_TASKS
        if catalog._gguf_path_task(entry.path) in media:
            return False
        return any(catalog._gguf_path_task(other.path) in media for other in main)

    def take_only_checkpoint(self) -> bool:
        from core.inference.diffusion_local_files import resolve_local_single_file

        name = resolve_local_single_file(str(self.root))
        if not name or not local_inventory._is_single_checkpoint_dir(self.root):
            return False
        self.own.add(self.root / name)
        return True

    # Folders with a config -------------------------------------------------------------------------------------------

    def take_model_folder(self) -> None:
        self._take_folder((), self.entries)
        self._take_named_code()
        self._question_foreign_weights()

    def _take_named_code(self) -> None:
        """Code a config names ("modeling_x.Class"), then the modules that code imports."""
        code = {
            (*e.parts[:-1], e.name[:-3]): e
            for e in self.entries
            if len(e.parts) <= 2 and e.name.endswith(".py") and not e.folder_link
        }
        if not code:
            return
        texts = {
            e.name: self._text(e.path)
            for e in self.entries
            if len(e.parts) == 1 and e.path in self.own and e.name.endswith(".json")
            if e.name in ("model_index.json", "modules.json") or e.name.endswith("config.json")
        }
        named = set(re.findall(r'"(\w+)\.\w+"', "\n".join(texts.values())))
        named |= set(re.findall(r'"(\w+)"', texts.get("model_index.json", "")))
        components = self._components(())
        todo = [
            key
            for key in code
            if key[-1] in named and (len(key) == 1 or key[0].lower() in components)
        ]
        todo += [key for key, e in code.items() if e.path in self.own]
        seen: set[tuple[str, ...]] = set()
        while todo:
            key = todo.pop()
            if key in seen or key not in code:
                continue
            seen.add(key)
            self.own.add(code[key].path)
            imports = re.findall(
                r"^\s*from\s+\.(\w+)\s+import", self._text(code[key].path), re.MULTILINE
            )
            todo += [(*key[:-1], name) for name in imports]

    def _question_foreign_weights(self) -> None:
        """A training run into a model's folder: weights the download did not bring, or an adapter beside full weights."""
        whole = bool(self._components(())) or any(
            len(e.parts) == 1
            and e.path in self.own
            and _WEIGHTS.search(e.name)
            and not _TRAINER_STATE.fullmatch(e.name)
            and not _ADAPTER_WEIGHTS.fullmatch(e.name)
            for e in self.entries
        )
        for entry in self.entries:
            if (
                entry.path not in self.own
                or entry.parts in self.records
                or entry.name.lower().endswith(".gguf")
                or not _WEIGHTS.search(entry.name)
            ):
                continue
            trained_here = len(entry.parts) == 1 or entry.parts[0].lower().startswith("checkpoint-")
            if self.records or whole and trained_here and _ADAPTER_WEIGHTS.fullmatch(entry.name):
                self.own.discard(entry.path)
                self.unclear.append(entry)

    def _take_sidecars(self) -> None:
        own = {
            (e.parts[:-1], n) for e in self.entries if e.path in self.own for n in _stems(e.name)
        }
        for entry in self.entries:
            found = _SIDECAR.fullmatch(entry.name)
            if not found or entry.folder_link:
                continue
            name = found[1].lower()
            partial = entry.name.lower().endswith(".incomplete") and len(entry.parts) == 1
            if (entry.parts[:-1], name) in own or partial and _LIBRARY_WEIGHTS.fullmatch(name):
                self.own.add(entry.path)

    @staticmethod
    def _text(path: Path) -> str:
        try:
            with open(_os_path(path), encoding = "utf-8", errors = "replace") as handle:
                return handle.read(1 << 20)
        except OSError:
            return ""

    def _components(self, parts: tuple[str, ...]) -> set[str]:
        folder = self.root.joinpath(*parts)
        names: set[str] = set()
        for index in ("model_index.json", "modular_model_index.json"):
            names |= {
                key.lower()
                for key, value in _read_json(folder / index).items()
                if isinstance(value, list)
            }
        try:
            with open(_os_path(folder / "modules.json"), encoding = "utf-8") as handle:
                modules = json.load(handle)
        except (OSError, ValueError):
            modules = []
        for module in modules if isinstance(modules, list) else []:
            if isinstance(module, dict) and isinstance(module.get("path"), str):
                names.add(module["path"].strip("/").split("/")[0].lower())
        return names - {""}

    def _take_folder(self, parts: tuple[str, ...], entries: list[_Entry]) -> None:
        depth = len(parts)
        here = [e for e in entries if len(e.parts) == depth + 1]
        components = self._components(parts)
        self._take_files(parts, here, components)
        inner: dict[str, list[_Entry]] = {}
        for entry in entries:
            if len(entry.parts) > depth + 1:
                inner.setdefault(entry.parts[depth], []).append(entry)
        for name, inside in inner.items():
            if name in (".cache", ".git", ".eval_results") and not parts:
                self.own |= {e.path for e in inside if e.path in self.papers}
            elif _STATE_FOLDERS.fullmatch(name):
                self.own |= {e.path for e in inside if not e.folder_link}
            elif name.lower() in _EXPORTS:
                kind = _EXPORTS[name.lower()]
                self.own |= {
                    e.path
                    for e in inside
                    if not e.folder_link
                    and (
                        kind.fullmatch("/".join(e.parts[depth + 1 :]))
                        or _MODEL_FILES.fullmatch(e.name)
                        or e.parts in self.records
                    )
                }
            elif name.lower() in components or _MODEL_FOLDERS.fullmatch(name):
                self._take_folder((*parts, name), inside)
            else:
                self._judge_stray(inside)

    def _take_files(self, parts: tuple[str, ...], here: list[_Entry], components: set[str]) -> None:
        indexed: set[str] = set()
        indexes: set[Path] = set()
        for entry in here:
            found = _INDEX.fullmatch(entry.name)
            if not found:
                continue
            weights = _read_json(entry.path).get("weight_map")
            if isinstance(weights, dict):
                indexed |= {str(v).lower() for v in weights.values()}
            elif not _LIBRARY_WEIGHTS.fullmatch(found[1]):
                continue
            indexes.add(entry.path)
        trained = any(
            _TRAINER_STATE.fullmatch(e.name) or e.name == "all_results.json" for e in here
        )
        others: list[_Entry] = []
        # A pipeline keeps its weights in its components, so none at the top is its own by default.
        named = bool(components)
        for entry in here:
            name = entry.name
            if entry.folder_link:
                if name.lower() in components:
                    self.own.add(entry.path)
            elif entry.path in self.papers:
                self.own.add(entry.path)
            elif self.keeps_ggufs and name.lower().endswith(".gguf"):
                continue
            elif (
                entry.parts in self.records
                or _MODEL_FILES.fullmatch(name)
                or _TRAINER_STATE.fullmatch(name)
                or entry.path in indexes
                or (trained and _TRAINER_REPORTS.fullmatch(name))
            ):
                self.own.add(entry.path)
                named = named or bool(_WEIGHTS.search(name) and not _TRAINER_STATE.fullmatch(name))
            elif name.lower() in indexed or _LIBRARY_WEIGHTS.fullmatch(name):
                self.own.add(entry.path)
                named = True
            elif _WEIGHTS.search(name):
                others.append(entry)
            else:
                self._judge_by_card(entry)
        others = [
            e
            for e in others
            if not e.name.lower().endswith(".gguf")
            and not self._is_listed(e)
            and not local_inventory._is_image_lora_file(e.path)
        ]
        # config.json beside one oddly named file: that file is the model.
        if others and not named and len({_SHARD.sub("", e.name.lower()) for e in others}) == 1:
            self.own |= {e.path for e in others}
        else:
            self.unclear += others

    def _judge_stray(self, inside: list[_Entry]) -> None:
        for entry in inside:
            if entry.folder_link or self._is_listed(entry):
                continue
            if (
                entry.path in self.litter
                or self.keeps_ggufs
                and entry.name.lower().endswith(".gguf")
            ):
                continue
            if entry.parts in self.records or entry.name.startswith("events.out.tfevents."):
                self.own.add(entry.path)
            elif _WEIGHTS.search(entry.name) and not local_inventory._is_image_lora_file(
                entry.path
            ):
                self.unclear.append(entry)
            else:
                self._judge_by_card(entry)

    def _judge_by_card(self, entry: _Entry) -> None:
        if self._on_card(entry):
            self.own.add(entry.path)

    def _on_card(self, entry: _Entry) -> bool:
        """Linked or shown by the card. A bare mention does not count: its example code may write that very file."""
        if self._linked is None:
            found = _CARD_LINK.findall(self._text(self.root / "README.md"))
            self._linked = {re.sub(r"^\./", "", unquote(link)) for link in found}
        return "/".join(entry.parts) in self._linked

    # Result ----------------------------------------------------------------------------------------------------------

    def _companions(self) -> set[Path]:
        """Config, tokenizer and card beside loose weights: they go only when nothing else would stay."""
        folders = {path.parent for path in self.own} | {self.root}
        return self.litter | {
            e.path
            for e in self.entries
            if not e.folder_link
            and not _WEIGHTS.search(e.name)
            and not self._is_listed(e)
            and (
                e.parts in self.records
                or (e.path in self.papers and e.parts[0] in (".cache", ".git"))
                or (
                    e.path.parent in folders
                    and (
                        e.path in self.papers or _MODEL_FILES.fullmatch(e.name) or self._on_card(e)
                    )
                )
            )
        }

    def plan(self) -> DeletePlan:
        plan = DeletePlan(self.root)
        self._take_sidecars()
        if self.unclear:
            plan.refusal = (
                f"This folder also holds {_names(self.unclear)}, which may belong to another model; move what you "
                "want to keep out of it, then delete the folder in your file manager"
            )
        elif not self.own:
            plan.refusal = "Studio cannot tell which files in this folder belong to the model; delete them in your file manager"
        if plan.refusal:
            return plan
        companions = self._companions()
        rest = [e for e in self.entries if e.path not in self.own and e.path not in companions]
        going = self.own if rest else self.own | companions
        gone = [e for e in self.entries if e.path in going]
        # Weights first: a file another program holds open stops the delete before the small files are gone.
        gone.sort(key = lambda e: (not _WEIGHTS.search(e.name), e.parts))
        plan.files = [e.path for e in gone]
        plan.size_bytes = sum(_size(path) for path in plan.files)
        left = [e for e in self.entries if e.path not in going]
        plan.kept = ["/".join(e.parts) for e in sorted(left, key = lambda e: e.path in companions)]
        emptied = {e.parts[:n] for e in gone for n in range(1, len(e.parts))}
        if rest:
            within = len(self.root.parts)
            for folder in self.folders:
                parts = folder.parts[within:]
                if parts in emptied or self.has_git and parts[0] == ".git":
                    plan.folders.append(folder)
        else:
            plan.folders = [self.root, *self.folders]
        return plan


def plan_delete(
    target: Path,
    formats: Collection[str],
    *,
    other_formats: Collection[str] = (),
    listed: Collection[Path] = (),
) -> DeletePlan:
    """``formats``: of the rows being deleted; ``other_formats``: of the rows that share the folder and stay."""
    is_link = local_inventory._is_link_component(target)
    if is_link and target.is_dir():
        return DeletePlan(target.parent, [target])
    if is_link or not target.is_dir():
        from utils.models.model_config import colocated_split_shards

        # A split GGUF row names its first shard only.
        shards, _ = colocated_split_shards(target)
        files = list(shards or [target])
        files += [side for f in files if (side := f.with_name(f"._{f.name}")).is_file()]
        size = sum(f.lstat().st_size for f in files if f.exists() and not f.is_symlink())
        return DeletePlan(target.parent, files, size)
    from utils.checkpoint_config import has_checkpoint_config

    folder = _Folder(target, listed, keeps_ggufs = "gguf" in other_formats)
    configured = (
        has_checkpoint_config(target)
        or (target / "adapter_config.json").is_file()
        or model_common._is_diffusers_pipeline_dir(target)
    )
    whole = configured and (bool(set(formats) - {"gguf"}) or not formats)
    if "gguf" in formats or not (whole or folder.take_only_checkpoint()):
        folder.take_ggufs()
    if whole:
        folder.take_model_folder()
    return folder.plan()


def foreign_files(root: Path) -> dict[str, Optional[int]]:
    """What Unsloth did not write into its training output or export: a file (None), or a folder and its file count."""
    entries = _walk(root)[0]
    models = {e.parts[:-1] for e in entries if e.name.endswith("config.json")}
    files = (_MODEL_FILES, _LIBRARY_WEIGHTS, _TRAINER_STATE, _TRAINER_REPORTS, _INDEX, _PAPERS)
    found: dict[str, Optional[int]] = {}
    for entry in entries:
        for depth, name in enumerate(entry.parts[:-1], 1):
            folder = "/".join(entry.parts[:depth])
            if _STATE_FOLDERS.fullmatch(name) or _STUDIO_STATE.fullmatch(name):
                break
            known = _MODEL_FOLDERS.fullmatch(name) or _STUDIO_FOLDERS.fullmatch(name)
            if not known and entry.parts[:depth] not in models:
                found[folder] = (found.get(folder) or 0) + 1
                break
        else:
            if not any(kind.fullmatch(entry.name) for kind in (*files, _STUDIO_FILES, _LITTER)):
                found["/".join(entry.parts)] = None
    return found


def _unlink(path: Path) -> None:
    text = _os_path(path)
    if os.path.isdir(text) and not os.path.islink(text):
        # A Windows junction; rmdir removes the link and leaves its target.
        os.rmdir(text)
        return
    try:
        os.unlink(text)
    except FileNotFoundError:
        pass
    except PermissionError:
        # Git marks its objects read-only, which Windows refuses to delete.
        if ".git" not in path.parts:
            raise
        os.chmod(text, stat.S_IWRITE)
        os.unlink(text)


def carry_out(plan: DeletePlan) -> None:
    for path in plan.files:
        _unlink(path)
    for folder in sorted(plan.folders, key = lambda p: len(p.parts), reverse = True):
        _rmdir_empty(folder)


def _rmdir_empty(folder: Path) -> bool:
    try:
        os.rmdir(_os_path(folder))
    except OSError:
        return False
    return True
