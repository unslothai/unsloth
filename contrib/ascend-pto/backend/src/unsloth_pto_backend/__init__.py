"""Private Qwen3-1.7B decoder candidate; install the device stack separately."""

import ctypes
from functools import lru_cache
from pathlib import Path
from contextlib import contextmanager
from weakref import ref
from threading import Lock

_attachment = Lock()


def native_directory():
    return Path(__file__).resolve().parent / "entry"


@lru_cache(maxsize = 1)
def load_vendor_runtime():
    """Register CANN kernel-loader symbols before loading any target device image."""
    handle = ctypes.CDLL("libruntime.so", mode = ctypes.RTLD_GLOBAL)
    getattr(handle, "rtDevBinaryRegister")
    return handle


def convert_w8(model, model_path):
    """Convert a freshly loaded private PEFT model using the selected frozen W8 contract."""
    _geometry(model)
    from .quantization import install

    return install(model, model_path, elide_casts = False)


def _geometry(model):
    config = model.config
    shape = (
        config.model_type,
        config.hidden_size,
        config.intermediate_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.vocab_size,
    )
    if shape != ("qwen3", 2048, 6144, 28, 16, 8, 128, 151936):
        raise ValueError("this private package requires the audited Qwen3-1.7B geometry")


@contextmanager
def decoder(model):
    """Own one already-converted model; release all temporary hooks on healthy exit."""
    _geometry(model)
    from .w8a16 import W8A16Linear
    from .scoped_backend import GenerationBackend
    from .grpo_decoder_graph import Controller

    layers = [layer for layer in model.modules() if type(layer) is W8A16Linear]
    if len(layers) != 196:
        raise ValueError("convert this private model with this package before attaching")
    if not _attachment.acquire(blocking = False):
        raise RuntimeError("a decoder already owns this process's Qwen3 installation")
    backend = None
    controller = None
    healthy = True
    primary = None
    old = [(layer, layer.phase_provider) for layer in layers]
    try:
        stage = native_directory()
        load_vendor_runtime()
        backend = GenerationBackend(model, stage)
        owner = ref(backend)

        def current_phase():
            active = owner()
            return active.phase_name if active is not None else "policy"

        for layer, _ in old:
            layer.phase_provider = current_phase
        controller = Controller(model, backend, stage, token_only = True)
        yield controller
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            healthy = not GenerationBackend.quarantined and (
                controller is None or not controller.generate_tokens.failed
            )
            if healthy and backend is not None:
                backend.restore()
                for layer, previous in old:
                    if layer.phase_provider is current_phase:
                        layer.phase_provider = previous
        except BaseException as cleanup_error:
            healthy = False
            if primary is None:
                raise
            primary.add_note(f"Decoder cleanup also failed: {cleanup_error!r}")
        finally:
            if healthy:
                _attachment.release()
