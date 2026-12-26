# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path
from typing import List, Optional

import typer

from unsloth_cli._inference import (
    SpeculativeType,
    collect_stream,
    configure_quiet_logging,
    connect_studio_server,
    image_part,
    load_chat_backend,
    mlx_distributed_info,
    mlx_distributed_uses_mpi,
    raise_on_streamed_error,
    server_load_opts,
    stream_to_stdout,
    use_plain_tracebacks,
    user_turn,
)


def inference(
    ctx: typer.Context,
    model: str = typer.Argument(..., help = "HF model id or local path."),
    prompt: str = typer.Argument(..., help = "Prompt to send to the model."),
    image: Optional[List[Path]] = typer.Option(
        None,
        "--image",
        help = "Image file to send with the prompt, for vision models. Repeat for several.",
    ),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar = "HF_TOKEN", help = "Hugging Face token if needed."
    ),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", "--temp", help = "Unset uses the model's recommended value."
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
        "",
        "--system-prompt",
        help = "Optional system prompt to prepend.",
    ),
    max_seq_length: int = typer.Option(
        0,
        "--max-seq-length",
        help = "Context length in tokens. 0 takes the checkpoint's trained window on GGUF "
        "and MLX, and 2048 on the transformers backend. A value that differs from a "
        "running Unsloth server's reloads the model.",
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
        help = "Show the model's <think> reasoning. Off by default so reasoning "
        "models answer directly instead of spending the token budget thinking.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help = "Show backend and llama-server logs (otherwise only the answer).",
    ),
    no_server: bool = typer.Option(
        False,
        "--no-server",
        help = "Load the model in-process even if an Unsloth server is running.",
    ),
):
    """Run a single inference using the specified model."""
    if not verbose:
        configure_quiet_logging()
    else:
        use_plain_tracebacks()

    # Read the images before the slow load, so a bad path fails at once.
    try:
        images = [image_part(path) for path in image or ()]
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1)

    is_mlx_distributed, rank, _world_size = mlx_distributed_info()
    if is_mlx_distributed and mlx_distributed_uses_mpi():
        if rank == 0:
            typer.echo(
                "Distributed `unsloth inference` with MPI is not supported by "
                "the current subprocess backend. Use a non-MPI MLX launcher "
                "backend such as ring/JACCL for now.",
                err = True,
            )
        raise typer.Exit(code = 1)

    # Under mlx.launch every rank must enter the local MLX path, not just rank 0 talking to a warm server.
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
    from unsloth_cli._model_catalog import ollama_load_target, ollama_system_prompt

    target = ollama_load_target(model)
    if target != model and not system_prompt:
        system_prompt = ollama_system_prompt(target)
    model = target
    from unsloth_cli._npu import npu_model_path, npu_needs_studio_message

    # An NPU model runs inside Unsloth Studio, never in this process.
    npu_path = npu_model_path(model)
    if npu_path and (no_server or is_mlx_distributed):
        typer.echo(f"Error: {npu_needs_studio_message(npu_path, no_server = True)}", err = True)
        raise typer.Exit(code = 1)
    chat_backend = (
        None
        if (no_server or is_mlx_distributed)
        else connect_studio_server(model, **server_load_opts(ctx, load_opts))
    )
    if chat_backend is None and npu_path:
        typer.echo(f"Error: {npu_needs_studio_message(npu_path, no_server = False)}", err = True)
        raise typer.Exit(code = 1)
    if chat_backend is None:
        chat_backend = load_chat_backend(model, **load_opts)
    try:
        if images and not getattr(chat_backend, "supports_images", False):
            if rank == 0:
                typer.echo(
                    f"Error: {model} is not a vision model, so it can't read --image.",
                    err = True,
                )
            raise typer.Exit(code = 1)
        try:
            stream = chat_backend.stream(
                [user_turn(prompt, images)],
                system_prompt = system_prompt,
                temperature = temperature,
                top_p = top_p,
                top_k = top_k,
                max_new_tokens = max_new_tokens,
                repetition_penalty = repetition_penalty,
                enable_thinking = think,
            )
        except (ValueError, RuntimeError) as exc:
            if rank == 0:
                typer.echo(f"Error: {exc}", err = True)
            raise typer.Exit(code = 1)
        stream = raise_on_streamed_error(stream)
        if rank == 0:
            typer.echo("Assistant:")
            try:
                stream_to_stdout(stream, show_thinking = think)
            except RuntimeError as exc:
                typer.echo(f"Error: {exc}", err = True)
                raise typer.Exit(code = 1)
        else:
            try:
                collect_stream(stream, show_thinking = think)
            except RuntimeError:
                if not is_mlx_distributed:
                    raise
                raise typer.Exit(code = 1)
    finally:
        chat_backend.close()
