"""Recognize callbacks whose normal module-call boundary is outside decoder replay."""

from functools import lru_cache
import hashlib
from pathlib import Path
import sys
from types import CodeType, FunctionType
from torch.nn import Embedding
from transformers import PreTrainedModel


@lru_cache(maxsize = 8)
def _verified(module, digest):
    try:
        source = Path(module.__file__).read_bytes()
        if hashlib.sha256(source).hexdigest() == digest:
            return compile(source, module.__file__, "exec", dont_inherit = True)
    except (OSError, TypeError, AttributeError):
        return None


def _from(hook, module_name, installer, callback, digest):
    module = sys.modules.get(module_name)
    if (
        module is None
        or type(hook) is not FunctionType
        or hook.__globals__ is not vars(module)
        or hook.__defaults__
        or hook.__kwdefaults__
    ):
        return False
    factory = getattr(module, installer, None) if isinstance(installer, str) else installer
    if type(factory) is not FunctionType or factory.__globals__ is not vars(module):
        return False
    verified = _verified(module, digest)
    if verified is None:
        return False
    containers = verified.co_consts
    if not isinstance(installer, str):
        containers = next(
            (
                code.co_consts
                for code in containers
                if isinstance(code, CodeType) and code.co_name == "PreTrainedModel"
            ),
            (),
        )
    if not any(isinstance(code, CodeType) and code == factory.__code__ for code in containers):
        return False
    return any(
        isinstance(code, CodeType) and code.co_name == callback and code is hook.__code__
        for code in factory.__code__.co_consts
    )


def _closure(fn):
    return dict(zip(fn.__code__.co_freevars, (cell.cell_contents for cell in fn.__closure__ or ())))


def _official_input_hook(base, module, registry, key, callback, post):
    owner = "unsloth.import_fixes"
    installer = "patch_enable_input_require_grads"
    digest = "818828d1f5c2fdb0fbd6c67b1e73f3495e89fd3085296f9d16213bf595d65c7c"
    bound = PreTrainedModel.enable_input_require_grads
    if not _from(bound, owner, installer, "_patched_single_enable_input_require_grads", digest):
        return False
    cells = _closure(bound)
    if post:
        expected = cells.get("make_inputs_require_grads")
    else:
        register = cells.get("register_inputs_embeds_hooks")
        if not _from(register, owner, installer, "register_inputs_embeds_hooks", digest):
            return False
        expected = _closure(register).get("make_inputs_embeds_require_grads")
    if callback is not expected or not _from(
        callback,
        owner,
        installer,
        "make_inputs_require_grads" if post else "make_inputs_embeds_require_grads",
        digest,
    ):
        return False
    # Only the registered handles created by this base model's patched installer.
    return any(
        handle.id == key and handle.hooks_dict_ref() is getattr(module, registry)
        for handle in vars(base).get("_require_grads_hooks", ())
    )


def supported_hook(outer, base, module, registry, key, hook):
    if type(hook) is not FunctionType:
        return False
    pre = registry == "_forward_pre_hooks"
    post = registry == "_forward_hooks"
    with_kwargs = key in getattr(module, registry + "_with_kwargs", {})
    always = key in getattr(module, registry + "_always_called", {})
    # Both public generation calls run the true LM and decoder Module.__call__
    # pre-hooks. inputs_embeds is unavailable at this endpoint, and no-grad
    # also makes the exact official pre-hooks leave the inputs untouched.
    embedding = module is base.model.embed_tokens and type(module) is Embedding
    if (embedding and post and not with_kwargs and not always) or (
        (module is base or module is base.model) and pre and with_kwargs and not always
    ):
        if _official_input_hook(base, module, registry, key, hook, post):
            return True
    if (
        module is base.model.embed_tokens
        and type(module) is Embedding
        and post
        and not with_kwargs
        and not always
    ):
        # This exact module still executes for each generated token. Both pinned
        # callbacks only mark the newly returned embedding as requiring grad.
        return not hook.__closure__ and (
            _from(
                hook,
                "unsloth_zoo.peft_utils",
                "requires_grad_for_gradient_checkpointing",
                "requires_grad_post_hook",
                "5cda0497e4deeafb1dad8140aa514265cffdc7085f72f188746eef2b51f88ef4",
            )
            or _from(
                hook,
                "transformers.modeling_utils",
                PreTrainedModel.enable_input_require_grads,
                "make_inputs_require_grads",
                "fde37eeec1333d2022b9f925907f707503d4199b7946a890adbd170b9c3a307f",
            )
        )
    if module is not outer and module is not base:
        return False
    if (
        pre
        and not with_kwargs
        and not always
        and _from(
            hook,
            "unsloth.models._utils",
            "_unsloth_install_pretrain_detector",
            "_mark",
            "9e33410a89446a4d0b11d9667d48af899e9e31fb1bf7076a37cb5c996b80d4e3",
        )
    ):
        marker = vars(module).get("_unsloth_pretrain_marker")
        return (
            type(marker) is dict
            and hook.__code__.co_freevars == ("marker",)
            and hook.__closure__[0].cell_contents is marker
            and getattr(marker.get("hook"), "id", None) == key
        )
    # Standard PEFT .generate skips outer Module.__call__ in both paths.
    # Only accept the actual pair registered on that same idle PEFT instance.
    if module is not outer or not (
        (pre and with_kwargs and not always) or (post and not with_kwargs and always)
    ):
        return False
    if not _from(
        hook,
        "unsloth.models._frozen_prefix",
        "install_frozen_prefix_skip",
        "_pre" if pre else "_post",
        "a4a371d87289716452faa683a3986e96fb7128de31393e56930af8bdf53aeb66",
    ):
        return False
    handles = vars(outer).get("_unsloth_frozen_prefix")
    cells = dict(zip(hook.__code__.co_freevars, (cell.cell_contents for cell in hook.__closure__)))
    state = cells.get("state")
    return (
        type(handles) is tuple
        and len(handles) == 2
        and handles[0 if pre else 1].id == key
        and type(state) is dict
        and "active" in state
        and state["active"] is None
        and (not pre or cells["model_ref"]() is outer)
    )
