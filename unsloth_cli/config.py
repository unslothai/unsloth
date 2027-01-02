# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import threading
from pathlib import Path
from typing import Literal, Optional, List

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


def _lower_str(value):
    return value.strip().lower() if isinstance(value, str) else value


def split_target_modules(value) -> list:
    return [m.strip() for m in str(value or "").split(",") if m.strip()]


class DataConfig(BaseModel):
    model_config = ConfigDict(extra = "forbid", validate_assignment = True, defer_build = True)

    dataset: Optional[str] = None
    local_dataset: Optional[List[str]] = None
    # raw and conversational are handled by format_and_template_dataset (raw = continued pretraining).
    format_type: Literal["auto", "alpaca", "chatml", "sharegpt", "conversational", "raw"] = "auto"

    _normalize_format_type = field_validator("format_type", mode = "before")(_lower_str)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra = "forbid", validate_assignment = True, defer_build = True)

    training_type: Literal["lora", "full"] = "lora"
    max_seq_length: int = Field(2048, ge = 1, le = 2_000_000)
    load_in_4bit: bool = True
    trust_remote_code: bool = False
    output_dir: Path = Path("./outputs")
    num_epochs: int = Field(3, ge = 0, le = 1000)
    learning_rate: float = Field(2e-4, gt = 0, lt = 1)
    batch_size: int = Field(2, ge = 1, le = 4096)
    gradient_accumulation_steps: int = Field(4, ge = 1, le = 4096)
    warmup_steps: int = Field(5, ge = 0, le = 1_000_000)
    # -1 is the Hugging Face "train by epochs" value that main accepted; keep it working like 0.
    max_steps: int = Field(0, ge = -1, le = 1_000_000)
    save_steps: int = Field(0, ge = 0, le = 1_000_000)
    weight_decay: float = Field(0.01, ge = 0, le = 10)
    random_seed: int = Field(3407, ge = 0, le = 2**32 - 1)
    packing: bool = False
    train_on_completions: bool = False
    gradient_checkpointing: Literal["unsloth", "true", "none"] = "unsloth"

    _normalize_training_type = field_validator("training_type", mode = "before")(_lower_str)

    @field_validator("gradient_checkpointing", mode = "before")
    @classmethod
    def _normalize_gradient_checkpointing(cls, value):
        # Same spellings the trainer's normalize_gradient_checkpointing accepts, incl. YAML booleans.
        if isinstance(value, bool):
            return "true" if value else "none"
        text = _lower_str(value)
        if text == "":
            return "unsloth"
        if text in ("1", "yes"):
            return "true"
        if text in ("false", "0", "no", "off"):
            return "none"
        return text


class LoraConfig(BaseModel):
    model_config = ConfigDict(extra = "forbid", validate_assignment = True, defer_build = True)

    lora_r: int = Field(64, ge = 1, le = 16_384)
    lora_alpha: int = Field(16, ge = 1, le = 32_768)
    lora_dropout: float = Field(0.0, ge = 0, lt = 1)
    target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    vision_all_linear: bool = False
    use_rslora: bool = False
    use_loftq: bool = False
    use_dora: bool = False
    finetune_vision_layers: bool = True
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra = "forbid", validate_assignment = True, defer_build = True)

    enable_wandb: bool = False
    wandb_project: str = Field(
        default_factory = lambda: os.environ.get("WANDB_PROJECT") or "unsloth-training"
    )
    wandb_token: Optional[str] = None
    enable_tensorboard: bool = False
    tensorboard_dir: str = "runs"
    hf_token: Optional[str] = None


class Config(BaseModel):
    model_config = ConfigDict(extra = "forbid", validate_assignment = True, defer_build = True)

    model: Optional[str] = None
    data: DataConfig = Field(default_factory = DataConfig)
    training: TrainingConfig = Field(default_factory = TrainingConfig)
    lora: LoraConfig = Field(default_factory = LoraConfig)
    logging: LoggingConfig = Field(default_factory = LoggingConfig)

    def apply_overrides(self, **kwargs):
        """Apply CLI overrides by matching arg names to config fields."""
        errors = []
        for key, value in kwargs.items():
            if value is None:
                continue
            try:
                if hasattr(self, key):
                    setattr(self, key, value)
                else:
                    for section in (self.data, self.training, self.lora, self.logging):
                        if hasattr(section, key):
                            setattr(section, key, value)
                            break
            except ValidationError as error:
                flag = "--" + key.replace("_", "-")
                for err in error.errors():
                    errors.append(f"  - {flag}: {err.get('msg', 'invalid value')}")
        if errors:
            raise ConfigError("\n".join(["Invalid command line options:", *errors]))
        if kwargs.get("local_dataset") is not None and kwargs.get("dataset") is None:
            self.data.dataset = None
        elif kwargs.get("dataset") is not None and kwargs.get("local_dataset") is None:
            self.data.local_dataset = None
        # --target-modules beats the config's vision_all_linear unless --vision-all-linear is passed.
        if (
            split_target_modules(kwargs.get("target_modules"))
            and kwargs.get("vision_all_linear") is None
        ):
            self.lora.vision_all_linear = False

    def ignored_target_modules(self, use_lora: bool, is_vision: bool) -> list:
        """The non-default target_modules that vision_all_linear overrides on this run."""
        if not (use_lora and is_vision and self.lora.vision_all_linear):
            return []
        listed = split_target_modules(self.lora.target_modules)
        default = split_target_modules(LoraConfig.model_fields["target_modules"].default)
        return [] if listed == default else listed

    def model_kwargs(self, use_lora: bool, is_vision: bool) -> dict:
        """Return kwargs for trainer.prepare_model_for_training()."""
        if (
            use_lora
            and is_vision
            and (self.lora.vision_all_linear or "target_modules" not in self.lora.model_fields_set)
        ):
            target_modules = "all-linear" if self.lora.vision_all_linear else None
        else:
            target_modules = split_target_modules(self.lora.target_modules) or None

        return {
            "use_lora": use_lora,
            "finetune_vision_layers": self.lora.finetune_vision_layers,
            "finetune_language_layers": self.lora.finetune_language_layers,
            "finetune_attention_modules": self.lora.finetune_attention_modules,
            "finetune_mlp_modules": self.lora.finetune_mlp_modules,
            "target_modules": target_modules,
            "lora_r": self.lora.lora_r,
            "lora_alpha": self.lora.lora_alpha,
            "lora_dropout": self.lora.lora_dropout,
            "use_gradient_checkpointing": self.training.gradient_checkpointing,
            "use_rslora": self.lora.use_rslora,
            "use_loftq": self.lora.use_loftq,
            "use_dora": self.lora.use_dora,
            "random_state": self.training.random_seed,
        }

    def training_kwargs(self) -> dict:
        """Return kwargs for trainer.start_training()."""
        return {
            "output_dir": str(self.training.output_dir),
            "num_epochs": self.training.num_epochs,
            "learning_rate": self.training.learning_rate,
            "batch_size": self.training.batch_size,
            "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
            "warmup_steps": self.training.warmup_steps,
            "max_steps": self.training.max_steps,
            "save_steps": self.training.save_steps,
            # Preserve the CLI's existing unlimited retention.
            "save_total_limit": 0,
            "weight_decay": self.training.weight_decay,
            "random_seed": self.training.random_seed,
            "packing": self.training.packing,
            "train_on_completions": self.training.train_on_completions,
            "max_seq_length": self.training.max_seq_length,
            "enable_wandb": self.logging.enable_wandb,
            "wandb_project": self.logging.wandb_project,
            "wandb_token": self.logging.wandb_token,
            "enable_tensorboard": self.logging.enable_tensorboard,
            "tensorboard_dir": self.logging.tensorboard_dir,
        }


class ConfigError(ValueError):
    pass


def _section_for_field(name: str) -> Optional[str]:
    for section, field_info in Config.model_fields.items():
        annotation = field_info.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if name in annotation.model_fields:
                return section
    return None


def _describe_unknown_key(loc: tuple) -> str:
    key = str(loc[-1])
    parent = str(loc[-2]) if len(loc) > 1 else None
    where = f"in section '{parent}'" if parent else "at the top level"
    canonical = key.replace("-", "_")
    section = _section_for_field(canonical)
    subject = "it" if canonical == key else f"'{canonical}'"

    if section is not None and section == parent:
        return f"unknown key '{key}' {where}: did you mean '{canonical}'?"
    if section is not None:
        return f"unknown key '{key}' {where}: {subject} belongs under '{section}:'"
    if canonical in Config.model_fields:
        if parent is None:
            return f"unknown key '{key}' {where}: did you mean '{canonical}'?"
        return f"unknown key '{key}' {where}: {subject} belongs at the top level"
    return f"unknown key '{key}' {where}"


def _config_error_message(path: Path, error: ValidationError) -> str:
    lines = [f"Invalid config file: {path}"]
    for err in error.errors():
        loc = tuple(err.get("loc") or ())
        if err.get("type") == "extra_forbidden" and loc:
            lines.append(f"  - {_describe_unknown_key(loc)}")
        elif not loc:
            got = type(err.get("input")).__name__
            article = "an" if got[:1].lower() in "aeiou" else "a"
            lines.append(
                f"  - the top level must be a mapping of keys and sections, not {article} {got}"
            )
        else:
            field = ".".join(str(part) for part in loc) or "config"
            lines.append(f"  - {field}: {err.get('msg', 'invalid value')}")
    return "\n".join(lines)


_SCHEMA_LOCK = threading.Lock()
_schemas_built = False


def _build_schemas() -> None:
    """Build the deferred validators once under a lock: concurrent first builds can corrupt them."""
    global _schemas_built
    if _schemas_built:
        return
    with _SCHEMA_LOCK:
        if not _schemas_built:
            for model in (DataConfig, TrainingConfig, LoraConfig, LoggingConfig, Config):
                model.model_rebuild()
            _schemas_built = True


def _load_yaml_config(text: str, path: Path):
    import io

    import yaml

    class _ConfigLoader(yaml.SafeLoader):
        def compose_mapping_node(self, anchor):
            mapping = super().compose_mapping_node(anchor)
            # Look at explicit keys before YAML expands merges, where overrides are valid.
            seen = set()
            for key, _ in mapping.value:
                if not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str":
                    continue
                if key.value in seen:
                    raise yaml.composer.ComposerError(
                        "while reading a config mapping",
                        mapping.start_mark,
                        f"duplicate key {key.value!r}",
                        key.start_mark,
                    )
                seen.add(key.value)
            return mapping

    try:
        # A stream, not a string: PyYAML quotes source lines (tokens too) in errors for strings.
        loader = _ConfigLoader(io.StringIO(text))
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()
    except yaml.YAMLError as error:
        raise ConfigError(f"Could not parse config file: {path}\n  - {error}") from None


def load_config(path: Optional[Path]) -> Config:
    """Load config from YAML/JSON file, or return defaults if no path given."""
    _build_schemas()
    if not path:
        return Config()

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    # utf-8-sig: drops a Notepad BOM, identical to utf-8 when there is none.
    try:
        text = path.read_text(encoding = "utf-8-sig")
    except UnicodeDecodeError as error:
        raise ConfigError(
            f"Could not read config file: {path}\n"
            f"  - {error}\n"
            f"  - config files must be UTF-8; re-save it as UTF-8 and try again"
        ) from None
    except OSError as error:
        raise ConfigError(f"Could not read config file: {path}\n  - {error}") from None

    if path.suffix.lower() in {".yaml", ".yml"}:
        data = _load_yaml_config(text, path)
    else:
        import json
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ConfigError(
                        f"Could not parse config file: {path}\n  - duplicate key {key!r}"
                    )
                result[key] = value
            return result

        try:
            data = json.loads(text.strip() or "{}", object_pairs_hook = unique_object)
        except json.JSONDecodeError as error:
            hint = (
                ""
                if path.suffix.lower() == ".json"
                else (
                    f"\n  - parsed as JSON because of the '{path.suffix}' extension; "
                    f"name it .yaml or .yml for YAML"
                )
            )
            raise ConfigError(f"Could not parse config file: {path}\n  - {error}{hint}") from None

    if data is None:
        data = {}

    try:
        return Config.model_validate(data)
    except ValidationError as error:
        raise ConfigError(_config_error_message(path, error)) from None
