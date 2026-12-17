# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

import typer

from unsloth_cli._inference import (
    SpeculativeType,
    chat_resident,
    chat_resident_key,
    collect_stream,
    configure_quiet_logging,
    connect_studio_server,
    ensure_studio_backend_path,
    image_part,
    load_chat_backend,
    mlx_distributed_info,
    mlx_distributed_uses_mpi,
    quiet_if_nonzero_mlx_rank,
    raise_on_streamed_error,
    render_columns,
    resolve_model_config,
    server_load_opts,
    stream_markdown,
    studio_chat_status,
    use_plain_tracebacks,
    user_turn,
    visible_text,
)

_HELP = (
    "Commands: /exit (quit), /reset (clear history), "
    "/think (toggle reasoning), /compare (base vs tuned), "
    "/image <path> (attach to your next message), /help"
)


def _names_a_file(path: str) -> bool:
    # Not Path.exists: it raises on names over 255 bytes, ending the chat.
    return os.path.exists(os.path.expanduser(path))


def _image_path(argument: str) -> str:
    # A path dragged into a terminal arrives quoted when it has spaces.
    argument = argument.strip()
    path = argument
    if len(path) >= 2 and path[0] == path[-1] and path[0] in "\"'":
        path = path[1:-1]
    if _names_a_file(path):
        return path
    # Or shell-escaped (Terminal.app / iTerm2 `\ `, GNOME `'\''`), which input() leaves in place.
    try:
        words = shlex.split(argument)
    except ValueError:
        return path
    if len(words) == 1 and _names_a_file(words[0]):
        return words[0]
    return path


def _you_prompt(colors: bool) -> str:
    # Must go through input(): readline redraws erase text they did not draw. GNU readline wants
    # \001/\002 around colors; libedit (macOS) prints those literally.
    try:
        import readline
    except ImportError:
        return "\n\x1b[1;36mYou: \x1b[0m" if colors else "\nYou: "
    libedit = (
        "libedit" in (readline.__doc__ or "") or getattr(readline, "backend", "") == "editline"
    )
    if not colors:
        return "\nYou: "
    if libedit:
        return "\n\x1b[1;36mYou: \x1b[0m"
    return "\n\001\x1b[1;36m\002You: \001\x1b[0m\002"


def _compare_blocked_reason(model_config) -> Optional[str]:
    if model_config.is_gguf:
        return (
            "GGUF models can't toggle adapters — load a LoRA fine-tune "
            "(transformers backend) to compare base vs tuned."
        )
    if not model_config.is_lora:
        return (
            "this isn't a LoRA adapter — compare turns the adapter off for the "
            "'base' column, so there's nothing to compare against."
        )
    return None


def _get_base_load_in_4bit(model_config) -> bool:
    """Determine load_in_4bit for base model based on tuned adapter precision."""
    if not model_config.is_lora or not model_config.path:
        return True

    try:
        import json
        from pathlib import Path

        adapter_cfg_path = Path(model_config.path) / "adapter_config.json"
        if not adapter_cfg_path.exists():
            return True

        with open(adapter_cfg_path, encoding = "utf-8") as f:
            adapter_cfg = json.load(f)

        trained_in_4bit = adapter_cfg.get("unsloth_load_in_4bit")
        if isinstance(trained_in_4bit, bool):
            return trained_in_4bit
        training_method = adapter_cfg.get("unsloth_training_method")
        if training_method == "lora":
            return False
        if training_method == "qlora":
            return True
        if (
            not training_method
            and model_config.base_model
            and "-bnb-4bit" not in model_config.base_model.lower()
        ):
            return False
        return True
    except Exception:
        return True


def _compare_needs_second_model() -> bool:
    # MLX cannot toggle the adapter off; probe quietly since detect_hardware() prints and imports torch.
    try:
        from studio.backend.utils.hardware import hardware as hw

        if hw.DEVICE is not None:
            return hw.DEVICE == hw.DeviceType.MLX
        if not hw.is_apple_silicon():
            return False
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


def _drain_available_stdin() -> None:
    """Drain already-buffered launcher stdin on nonzero distributed ranks."""
    try:
        import os
        from select import select

        fd = sys.stdin.fileno()
        while select([fd], [], [], 0)[0]:
            if not os.read(fd, 8192):
                break
    except Exception:
        return


def _resident_targets(loaded: str, quant: str) -> set[str]:
    """Include the cached file only when the Hub id and quant identify one revision."""
    targets = {loaded}
    if not quant:
        return targets
    from unsloth_cli.commands.start import _is_hub_model_id

    repo = loaded.removesuffix(f":{quant}")
    if not _is_hub_model_id(repo):
        return targets
    try:
        from hub.utils.gguf import list_local_gguf_variants
        from hub.utils.gguf_sources import gguf_cache_snapshots

        # Two cache roots can hold the same revision. A different revision or
        # checkpoint is a real choice, even if the picker labels are identical.
        matches = {}
        for snapshot in gguf_cache_snapshots(repo):
            variants, _ = list_local_gguf_variants(str(snapshot))
            for variant in variants:
                if variant.quant and variant.quant.casefold() == quant.casefold():
                    key = (snapshot.name, variant.filename)
                    matches.setdefault(key, set()).add(str(snapshot / variant.filename))
        if len(matches) == 1:
            targets.update(next(iter(matches.values())))
    except (ImportError, OSError, ValueError, RuntimeError):
        # An unavailable cache should never prevent attaching to a live model.
        pass
    return targets


def _pick_model(console, status: Optional[dict] = None) -> str:
    ensure_studio_backend_path()
    from unsloth_cli._model_catalog import NON_CHAT_TASKS, ModelEntry, list_chat_models
    from unsloth_cli._model_picker import pick_model_entry

    status = status or {}
    loaded = chat_resident(status)
    if not loaded:
        return pick_model_entry(console).model
    quant = status.get("gguf_variant") or ""
    name = loaded.removesuffix(f":{quant}").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    current = ModelEntry("Loaded in Unsloth", name, quant, loaded)
    targets = _resident_targets(loaded, quant)
    alternatives = [row for row in list_chat_models() if row.model not in targets]
    # is_diffusion identifies DiffusionGemma, which can chat. Keep the switch
    # confirmation and resident guard even when the current model cannot chat.
    if not (
        status.get("is_audio")
        or status.get("audio_type") == "whisper"
        or status.get("task") in NON_CHAT_TASKS
        or status.get("can_chat") is False
        or (status.get("capabilities") or {}).get("can_chat") is False
    ):
        alternatives.insert(0, current)
    entry = pick_model_entry(console, entries = alternatives)
    if entry is current or status.get("multi_model_mode") not in (None, "off"):
        return entry.model
    console.print(f"Switching the Unsloth server from {name} to {entry.name}.", markup = False)
    console.print("This unloads the current model for every attached session.")
    if not typer.confirm("Continue?", default = False):
        raise typer.Exit(code = 1)
    return entry.model


def chat(
    ctx: typer.Context,
    model: Optional[str] = typer.Argument(
        None, help = "HF model id or local path. Omit to pick one of your local models."
    ),
    image: Optional[List[Path]] = typer.Option(
        None,
        "--image",
        help = "Image file to attach to your first message, for vision models. Repeat for "
        "several; attach more later with /image <path>.",
    ),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar = "HF_TOKEN", help = "Hugging Face token if needed."
    ),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", help = "Unset uses the model's recommended value."
    ),
    top_p: Optional[float] = typer.Option(
        None, "--top-p", help = "Unset uses the model's recommended value."
    ),
    top_k: Optional[int] = typer.Option(
        None, "--top-k", help = "Unset uses the model's recommended value."
    ),
    max_new_tokens: Optional[int] = typer.Option(
        None,
        "--max-new-tokens",
        help = "Cap on generated tokens. Unset lets a reply use whatever the "
        "model's context window leaves free after the conversation.",
    ),
    repetition_penalty: Optional[float] = typer.Option(
        None, "--repetition-penalty", help = "Unset leaves it off (1.0)."
    ),
    system_prompt: str = typer.Option(
        "", "--system-prompt", help = "Optional system prompt for the conversation."
    ),
    max_seq_length: int = typer.Option(
        0,
        "--max-seq-length",
        "--context-length",
        help = "Runtime context length in tokens (0 = model default for GGUF and MLX; 2048 "
        "for hub models). --context-length works too. A value that differs from a running "
        "Unsloth server's reloads the model; left unset, an NPU model it already has loaded "
        "keeps its context.",
    ),
    load_in_4bit: bool = typer.Option(
        True,
        "--load-in-4bit/--no-load-in-4bit",
        help = "Load the model in 4-bit. Left unset, a running Unsloth server that already "
        "has this model loaded keeps its precision.",
    ),
    trust_remote_code: bool = typer.Option(
        False,
        "--trust-remote-code",
        help = "Run the model repo's own code, for architectures this transformers does not "
        "implement. Only for repositories you trust: it executes Python from the repo in "
        "this process.",
    ),
    tensor_parallel: bool = typer.Option(
        False,
        "--tensor-parallel/--no-tensor-parallel",
        help = (
            "Split a GGUF across GPUs by tensor (--split-mode tensor) instead "
            "of by layer. Under non-MPI mlx.launch, select MLX tensor "
            "parallel mode instead of pipeline mode."
        ),
    ),
    speculative_type: Optional[SpeculativeType] = typer.Option(
        None,
        "--speculative-type",
        help = "Speculative decoding mode for GGUF models, including DSpark sidecar discovery.",
    ),
    spec_draft_n_max: Optional[int] = typer.Option(
        None,
        "--spec-draft-n-max",
        min = 1,
        max = 16,
        help = "Maximum draft tokens per step for MTP or DSpark (1..16).",
    ),
    llama_extra_args: Optional[List[str]] = typer.Option(
        None,
        "--llama-extra-arg",
        help = (
            "Extra llama-server arg for GGUF models. Repeat for multiple "
            "tokens, e.g. --llama-extra-arg=--top-k --llama-extra-arg 20."
        ),
    ),
    think: bool = typer.Option(
        False,
        "--think/--no-think",
        help = "Start with the model's <think> reasoning shown. Toggle live with /think.",
    ),
    compare: bool = typer.Option(
        False,
        "--compare/--no-compare",
        help = "Answer each prompt twice — base vs fine-tuned — side by side. "
        "Needs a LoRA adapter. Toggle live with /compare.",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help = "Show backend and llama-server logs."
    ),
    image_generator: Optional[str] = typer.Option(
        None,
        "--image-generator",
        help = "Let chat swap to this local text-to-image model for image requests, then restore the text model.",
    ),
    no_server: bool = typer.Option(
        False,
        "--no-server",
        help = "Load the model in-process even if an Unsloth server is running.",
    ),
):
    """Start an interactive chat with a model (loads once, stays warm)."""
    if not verbose:
        configure_quiet_logging()
    else:
        use_plain_tracebacks()

    from rich.console import Console

    console = Console()
    err = Console(stderr = True)
    is_mlx_distributed, rank, _world_size = mlx_distributed_info()
    should_print = rank == 0
    image_swap_requirement = (
        "--image-generator requires a local Unsloth server and a single GGUF or Transformers chat."
    )
    if image_generator and (compare or no_server or is_mlx_distributed):
        raise typer.BadParameter(image_swap_requirement)

    if is_mlx_distributed and mlx_distributed_uses_mpi():
        if should_print:
            err.print(
                "Distributed `unsloth chat` with MPI needs rank-0 prompt broadcast, "
                "which is not enabled yet. Use a non-MPI MLX launcher backend "
                "such as ring/JACCL for now.",
                style = "red",
                markup = False,
            )
        raise typer.Exit(code = 1)

    if image and is_mlx_distributed:
        if should_print:
            err.print(
                "Distributed `unsloth chat` does not take images yet.",
                style = "red",
                markup = False,
            )
        raise typer.Exit(code = 1)
    # Read the images before the slow load, so a bad path fails at once.
    try:
        pending_images = [image_part(path) for path in image or ()]
    except ValueError as exc:
        err.print(f"Error: {exc}", style = "red", markup = False)
        raise typer.Exit(code = 1)

    picker_guard = {}
    attach_native = False
    resident = None
    warm_gguf = False
    if model is None:
        if is_mlx_distributed:
            if should_print:
                err.print(
                    "Distributed `unsloth chat` requires an explicit model id or path.",
                    style = "red",
                    markup = False,
                )
            raise typer.Exit(code = 1)
        studio_status = None if no_server else studio_chat_status()
        status = studio_status or {}
        if status.get("loading") or status.get("load_in_flight"):
            err.print("Studio is loading a model. Wait for it to finish and try again.")
            raise typer.Exit(code = 1)
        model = _pick_model(console, studio_status)
        # Even if Studio only appeared while the picker was open, never replace an unseen model.
        resident = chat_resident(status)
        key = chat_resident_key(status)
        if resident and not key:
            err.print("Studio cannot identify this native model. Update Studio or unload it first.")
            raise typer.Exit(code = 1)
        picker_guard = {"expected_resident": key} if key else {"require_idle": True}
        warm_gguf = bool(resident and model == resident and status.get("is_gguf"))
        attach_native = warm_gguf and not status.get("model_identifier")
        if attach_native:
            if image_generator:
                err.print(
                    "Studio cannot restore a native file after image swapping. "
                    "Pass its path explicitly or omit --image-generator."
                )
                raise typer.Exit(code = 1)
            # A native file lease cannot be replayed by the CLI to reload different settings.
            if any(
                ctx.get_parameter_source(option).name == "COMMANDLINE"
                for option in (
                    "max_seq_length",
                    "load_in_4bit",
                    "tensor_parallel",
                    "speculative_type",
                    "spec_draft_n_max",
                    "llama_extra_args",
                    "trust_remote_code",
                )
            ):
                err.print(
                    "A native Studio model cannot accept load options. Pass its path explicitly."
                )
                raise typer.Exit(code = 1)
            picker_guard["attach_native"] = True
    from unsloth_cli._model_catalog import (
        ollama_load_target,
        ollama_system_prompt,
        resident_config_target,
    )

    target = model if attach_native else ollama_load_target(model)
    if target != model and not system_prompt:
        system_prompt = ollama_system_prompt(target)
    model = target

    from unsloth_cli._npu import npu_model_path, npu_needs_studio_message

    # An NPU model runs inside Unsloth Studio, never in this process: no HF config to resolve.
    npu_path = None if attach_native else npu_model_path(model)
    if warm_gguf:
        # Studio can serve a gated GGUF even when the CLI cannot read its Hub metadata.
        model_config = SimpleNamespace(
            display_name = model, is_gguf = True, is_lora = False, unresolved = True
        )
    elif npu_path:
        if image_generator:
            raise typer.BadParameter(image_swap_requirement)
        model = npu_path
        model_config = SimpleNamespace(
            display_name = npu_path.split(":", 1)[1],
            is_gguf = False,
            is_lora = False,
            path = None,
            base_model = None,
            gguf_variant = None,
        )
        if no_server or is_mlx_distributed:
            if should_print:
                err.print(
                    npu_needs_studio_message(npu_path, no_server = True),
                    style = "red",
                    markup = False,
                )
            raise typer.Exit(code = 1)
    else:
        # Resolve first so --compare can be rejected before the slow load.
        with quiet_if_nonzero_mlx_rank():
            model_config = resolve_model_config(
                resident_config_target(model) if model == resident else model,
                hf_token = hf_token,
                defer_hub_errors = not (no_server or is_mlx_distributed),
            )
    compare_blocked = _compare_blocked_reason(model_config)
    if is_mlx_distributed:
        compare_blocked = (
            "distributed MLX chat does not support compare mode yet because it "
            "would need a second distributed worker group on the same ranks"
        )
    if compare and compare_blocked:
        if should_print:
            err.print(f"--compare unavailable: {compare_blocked}", style = "red", markup = False)
        raise typer.Exit(code = 1)

    load_opts = dict(
        hf_token = hf_token,
        max_seq_length = max_seq_length,
        load_in_4bit = load_in_4bit,
        tensor_parallel = tensor_parallel,
        llama_extra_args = llama_extra_args,
    )
    if trust_remote_code:
        load_opts["trust_remote_code"] = trust_remote_code
    if speculative_type is not None:
        load_opts["speculative_type"] = speculative_type
    if spec_draft_n_max is not None:
        load_opts["spec_draft_n_max"] = spec_draft_n_max

    # Prefer a running Unsloth server: instant starts, model shared with the UI.
    chat_backend = (
        None
        if (no_server or is_mlx_distributed)
        else connect_studio_server(
            model,
            **server_load_opts(ctx, load_opts),
            **({"image_generator": image_generator} if image_generator else {}),
            **picker_guard,
        )
    )
    server_mode = chat_backend is not None
    if attach_native and not server_mode:
        err.print("Studio disconnected. Run unsloth chat again.")
        raise typer.Exit(code = 1)
    if npu_path and not server_mode:
        if should_print:
            err.print(
                npu_needs_studio_message(npu_path, no_server = False),
                style = "red",
                markup = False,
            )
        raise typer.Exit(code = 1)
    if image_generator:
        if not server_mode:
            raise typer.BadParameter(image_swap_requirement)
        compare_blocked = "image swapping needs the model slot for one text model"
    if server_mode and should_print:
        console.print(
            "(Unsloth server connected — model stays warm after /exit)",
            style = "bright_black",
        )
    else:
        if getattr(model_config, "unresolved", False):
            model_config = resolve_model_config(model, hf_token = hf_token)
        chat_backend = load_chat_backend(model, model_config = model_config, **load_opts)

    name = model_config.display_name or model
    # Name the quant the server kept, not the local pick (a local dir's display name is a file stem).
    kept = getattr(chat_backend, "gguf_variant", None) if server_mode else None
    picked = getattr(model_config, "gguf_variant", None)
    if kept and kept != picked:
        if picked:
            base = name.removesuffix(f" ({picked})")
        else:
            base = model.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        name = f"{base} ({kept})"
    supports_images = bool(getattr(chat_backend, "supports_images", False))
    if pending_images and not supports_images:
        chat_backend.close()
        err.print(
            f"Error: {name} is not a vision model, so it can't read --image.",
            style = "red",
            markup = False,
        )
        raise typer.Exit(code = 1)
    show_thinking = think
    compare_mode = compare
    messages = []

    # Compare's base column: local MLX loads the base separately; Unsloth and local CUDA just toggle the adapter.
    dual_compare = compare_blocked is None and not server_mode and _compare_needs_second_model()
    base_backend = None

    def load_base_for_compare():
        nonlocal base_backend
        if base_backend is not None:
            return True
        base_id = model_config.base_model
        if not base_id:
            if should_print:
                console.print(
                    "(compare unavailable: this adapter doesn't record its base model)",
                    style = "yellow",
                )
            return False
        if should_print:
            console.print(
                f"(loading base model {base_id} for compare — keeps two models in memory)",
                style = "bright_black",
                markup = False,
            )
        try:
            base_load_opts = dict(load_opts)
            base_load_opts["load_in_4bit"] = _get_base_load_in_4bit(model_config)
            base_backend = load_chat_backend(base_id, fresh_backend = True, **base_load_opts)
        except Exception as exc:
            if should_print:
                err.print(f"(base model load failed: {exc})", style = "red", markup = False)
            return False
        return True

    if compare and dual_compare and not load_base_for_compare():
        raise typer.Exit(code = 1)

    def generate(backend = None, use_adapter = None):
        # Reads messages and show_thinking live, so /reset and /think apply.
        stream = (backend or chat_backend).stream(
            messages,
            system_prompt = system_prompt,
            temperature = temperature,
            top_p = top_p,
            top_k = top_k,
            max_new_tokens = max_new_tokens,
            repetition_penalty = repetition_penalty,
            enable_thinking = show_thinking,
            use_adapter = use_adapter,
        )
        return raise_on_streamed_error(stream)

    if should_print:
        console.print()
        console.print(f"Chatting with {name}", style = "bold green", markup = False)
        console.print(_HELP, style = "bright_black")

    # legacy_windows: pre-VT consoles print raw ANSI as ←[1;36m garbage.
    you_prompt = (
        _you_prompt(console.is_terminal and not console.legacy_windows) if should_print else ""
    )
    assistant_label = "[bold magenta]Assistant:[/bold magenta]"

    try:
        while True:
            if should_print:
                try:
                    user = input(you_prompt)
                except (EOFError, KeyboardInterrupt):
                    if should_print:
                        console.print()
                    user = "/exit"
                turn = {"type": "turn", "text": user}
            else:
                turn = None

            if is_mlx_distributed:
                try:
                    turn = chat_backend.share_distributed_object(turn, timeout = None)
                    if not should_print:
                        _drain_available_stdin()
                except Exception as exc:
                    if should_print:
                        err.print(
                            f"\n(error sharing chat turn: {exc})",
                            style = "red",
                            markup = False,
                        )
                    raise typer.Exit(code = 1)
            if not turn:
                continue
            text = str(turn.get("text", ""))
            user = text.strip()

            if not user:
                continue
            if user in ("/exit", "/quit"):
                break
            if user == "/reset":
                messages = []
                pending_images = []
                if should_print:
                    console.print("(history cleared)", style = "bright_black")
                continue
            if user == "/image" or user.startswith("/image "):
                if not should_print:
                    continue
                path = _image_path(user[len("/image") :])
                if is_mlx_distributed:
                    console.print("(distributed chat does not take images yet)", style = "yellow")
                elif not supports_images:
                    console.print(
                        f"({name} is not a vision model, so it can't read images)",
                        style = "yellow",
                        markup = False,
                    )
                elif not path:
                    console.print("(usage: /image <path>)", style = "yellow")
                else:
                    try:
                        pending_images.append(image_part(path))
                    except ValueError as exc:
                        console.print(f"({exc})", style = "yellow", markup = False)
                    else:
                        count = len(pending_images)
                        noun = "image" if count == 1 else "images"
                        console.print(
                            f"({count} {noun} attached to your next message)",
                            style = "bright_black",
                        )
                continue
            if user == "/think":
                show_thinking = not show_thinking
                if should_print:
                    state = "on" if show_thinking else "off"
                    console.print(f"(thinking {state})", style = "bright_black")
                continue
            if user == "/compare":
                if compare_blocked:
                    if should_print:
                        console.print(f"(compare unavailable: {compare_blocked})", style = "yellow")
                    continue
                if not compare_mode and dual_compare and not load_base_for_compare():
                    continue
                compare_mode = not compare_mode
                if should_print:
                    state = "on" if compare_mode else "off"
                    console.print(f"(compare {state})", style = "bright_black")
                continue
            if user in ("/help", "/?"):
                if should_print:
                    console.print(_HELP, style = "bright_black")
                continue

            messages.append(user_turn(text, pending_images))
            sent_images, pending_images = pending_images, []

            try:
                if compare_mode:
                    if should_print:
                        console.print("(comparing base vs tuned…)", style = "bright_black")
                    if dual_compare:
                        base_text = collect_stream(generate(backend = base_backend), show_thinking)
                        tuned_text = collect_stream(generate(), show_thinking)
                    else:
                        base_text = collect_stream(generate(use_adapter = False), show_thinking)
                        tuned_text = collect_stream(generate(use_adapter = True), show_thinking)
                    if should_print:
                        console.print()
                        render_columns(
                            "base", base_text, f"{name} (tuned)", tuned_text, console = console
                        )
                    answer = tuned_text
                else:
                    if should_print:
                        console.print(assistant_label)
                        answer = stream_markdown(generate(), show_thinking, console = console)
                    else:
                        answer = collect_stream(generate(), show_thinking)
            except KeyboardInterrupt:
                # Ctrl-C aborts this answer only; drop the unanswered turn, keep its images for a retry.
                if should_print:
                    console.print("\n(interrupted)", style = "bright_black")
                messages.pop()
                pending_images = sent_images
                continue
            except Exception as exc:
                if should_print:
                    err.print(f"\n(error: {exc})", style = "red", markup = False)
                messages.pop()
                if is_mlx_distributed:
                    raise typer.Exit(code = 1)
                continue

            if should_print and getattr(chat_backend, "reply_hit_token_limit", False):
                hint = (
                    "raise or omit --max-new-tokens"
                    if max_new_tokens is not None
                    else "/reset to clear the history, or reload with a larger --max-seq-length"
                )
                console.print(
                    f"(reply stopped at the token limit — {hint})",
                    style = "bright_black",
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": visible_text(answer, show_thinking = False, final = True),
                }
            )
    finally:
        chat_backend.close()
        if base_backend is not None:
            base_backend.close()
        if should_print:
            err.print("\nBye.", style = "bright_black")
