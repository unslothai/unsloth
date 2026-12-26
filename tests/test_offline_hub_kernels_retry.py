# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""transformers >= 5.25 kernelizes every load by default; offline (HF_HUB_OFFLINE) with the Hub kernel not cached,
the kernels package raised and the whole load failed (Inkling 2 / Qwen4 GGUF runs on transformers 5.27)."""

import ast
import contextvars
import functools
import os
import re
import sys
import types
import weakref
from pathlib import Path

import pytest

LOADER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "loader.py"
_NAMES = {
    "_OFFLINE_KERNEL_MISS",
    "_DEFAULT_HUB_KERNELS",
    "_HUB_KERNEL_FORWARDS",
    "_raised_in_kernels",
    "_offline_kernel_miss",
    "_print_best_effort",
    "_set_use_kernels_or_skip",
    "_HUB_KERNELS_ENV",
    "_HUB_KERNELS_SAID",
    "_HUB_SCAN_KERNELS",
    "_needs_hub_kernels",
    "_say_hub_kernels_on",
    "_patch_from_pretrained_offline_kernels",
}
_MISS = (
    "Version 7 of 'kernels-community/mamba-ssm' is not available in the local cache and Hugging Face Hub is in "
    "offline mode. Download the kernel while online first, or pass an explicit `revision=<commit>`."
)
_TRUST = (
    "Kernel repository 'kernels-community/activation' could not verify publisher trust status. Set "
    "trust_remote_code=True or add the repository ID to the trust_remote_code allowlist to allow loading "
    "kernels from untrusted sources."
)


_KERNELS_DIR = os.path.join(os.sep, "site-packages", "kernels")


def _raised_in_kernels_package(error):
    """error raised from a frame inside the (fake) kernels package, as kernels' Hub and resolver errors are."""
    code = compile(
        "def resolve(error):\n    raise error\n",
        os.path.join(_KERNELS_DIR, "_internals", "hf_hub.py"),
        "exec",
    )
    ns = {}
    exec(code, ns)
    try:
        ns["resolve"](error)
    except Exception as raised:
        return raised


class _Norm:
    """A layer with a class forward; hashable by identity like nn.Module."""

    def __init__(self, **attrs):
        vars(self).update(attrs)

    def forward(self):
        return "torch"


def _fake_pretrained_model(error):
    class PreTrainedModel:
        """from_pretrained's tail as in transformers 5.27: weights in, then set_use_kernels."""

        def __init__(self):
            self.resets, self._use_kernels = 0, False
            # A submodule with an instance-level forward, which kernelize and its reset delete.
            self.norm = _Norm(forward = "hook", _old_forward = "custom")

        def modules(self):
            return [self, self.norm]

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            use_kernels = kwargs.pop("use_kernels", None)
            if os.environ.get("USE_HUB_KERNELS", "YES").upper() not in ("1", "YES"):
                use_kernels = False
            model = cls()
            model.set_use_kernels(
                True if use_kernels is None else use_kernels, kwargs.get("kernel_config")
            )
            return model

        def set_use_kernels(
            self,
            use_kernels,
            kernel_config = None,
            mode = None,
            device_map = None,
        ):
            if use_kernels:
                self._use_kernels = True
                vars(self.norm).pop("forward", None)
                self.norm._old_forward = types.MethodType(lambda norm: "kernel", self.norm)
                self.norm._kernel_repo = "kernels-community/rmsnorm"
                self._kernels_device = "cuda"
                failure = vars(self).get("fail", error)
                if failure is not None:
                    raise failure

        def train(self, mode = True):
            """transformers' train(): a kernelized model re-kernelizes for the new mode (kernels_mode setter)."""
            if "child" in vars(self):
                self.child.train(mode)
            if self._use_kernels:
                self.set_use_kernels(True, mode = "training" if mode else "inference")
            return self

        def reset_kernels(self):
            vars(self.norm).pop("forward", None)
            vars(self.norm).pop("_kernel_repo", None)
            self.norm._old_forward = "class"
            self.resets += 1
            self._use_kernels = False

    return PreTrainedModel


@pytest.fixture
def patched(monkeypatch):
    """The real helpers compiled from loader.py source, installed on a fake transformers. Hub kernels are on by
    USE_HUB_KERNELS unless the test takes them off."""
    monkeypatch.setenv("USE_HUB_KERNELS", "1")

    def install(error):
        cls = _fake_pretrained_model(error)
        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(PreTrainedModel = cls))
        kernels = types.SimpleNamespace(__file__ = os.path.join(_KERNELS_DIR, "__init__.py"))
        monkeypatch.setitem(sys.modules, "kernels", kernels)
        tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
        nodes = [
            n
            for n in tree.body
            if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in _NAMES)
            or (
                isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) in _NAMES for t in n.targets)
            )
        ]
        assert len(nodes) == len(_NAMES)
        ns = {
            "sys": sys,
            "os": os,
            "re": re,
            "contextvars": contextvars,
            "functools": functools,
            "weakref": weakref,
        }
        exec(compile(ast.Module(body = nodes, type_ignores = []), str(LOADER), "exec"), ns)
        ns["_patch_from_pretrained_offline_kernels"]()
        return cls

    return install


@pytest.mark.parametrize("kwargs", [{}, {"use_kernels": None}, {"kernel_config": None}])
def test_hub_kernels_are_off_by_default(patched, monkeypatch, capsys, kwargs):
    monkeypatch.delenv("USE_HUB_KERNELS")
    model = patched(ValueError(_MISS)).from_pretrained("repo", **kwargs)
    model.train()
    model.train(False)
    assert not model._use_kernels and model.resets == 0
    assert model.norm.forward == "hook" and "_kernel_repo" not in vars(model.norm)
    assert capsys.readouterr().out == ""


def test_a_model_with_mamba_layers_keeps_hub_kernels_and_says_so(patched, monkeypatch, capsys):
    monkeypatch.delenv("USE_HUB_KERNELS")
    cls = patched(None)
    scan = type("Func", (), {"kernel_layer_name": "selective_scan_fn"})()
    init = cls.__init__

    def with_scan(self):
        init(self)
        self.norm._kernel_funcs = {"scan": scan}

    monkeypatch.setattr(cls, "__init__", with_scan)
    assert cls.from_pretrained("repo")._use_kernels
    assert not cls.from_pretrained("repo", use_kernels = False)._use_kernels
    assert capsys.readouterr().out.count("Hub kernels are on") == 1


@pytest.mark.parametrize(
    "env, kwargs, on",
    [
        (None, {"use_kernels": True}, True),
        (None, {"kernel_config": object()}, True),
        (None, {"kernels_mode": 1}, True),
        (None, {"use_kernels": False}, False),
        (None, {"use_kernels": False, "kernel_config": object()}, False),
        ("NO", {}, False),
        ("NO", {"use_kernels": True}, False),
        ("1", {}, True),
        ("YES", {}, True),
        ("1", {"use_kernels": False}, False),
    ],
)
def test_the_users_choice_wins_and_is_logged_once(patched, monkeypatch, capsys, env, kwargs, on):
    if env is None:
        monkeypatch.delenv("USE_HUB_KERNELS")
    else:
        monkeypatch.setenv("USE_HUB_KERNELS", env)
    cls = patched(None)
    assert [cls.from_pretrained("repo", **kwargs)._use_kernels for _ in range(2)] == [on, on]
    assert capsys.readouterr().out.count("Hub kernels are on") == int(on)


def test_offline_kernel_miss_keeps_the_loaded_model(patched, capsys):
    cls = patched(ValueError(_MISS))
    model = cls.from_pretrained("repo", local_files_only = True)
    assert model.resets == 1 and not model._use_kernels
    assert (model.norm.forward, model.norm._old_forward) == ("hook", "custom")
    assert "_kernels_device" not in vars(model)
    out = capsys.readouterr().out
    assert "'kernels-community/mamba-ssm' is not available" in out
    assert "Load once online" in out


@pytest.mark.parametrize(
    "error",
    [
        ValueError(_TRUST),
        RuntimeError(
            "401 Client Error: Unauthorized for url: https://huggingface.co/api/organizations/x"
        ),
        RuntimeError("429 Client Error: Too Many Requests"),
    ],
)
def test_error_raised_inside_kernels_keeps_the_loaded_model(patched, capsys, error):
    # Online lookups that cannot complete: trust unverifiable, token refused, rate limited.
    model = patched(_raised_in_kernels_package(error)).from_pretrained("repo")
    assert model.resets == 1
    out = capsys.readouterr().out
    assert str(error).split(". ")[0] in out
    assert "Load once online" not in out


def test_same_text_raised_outside_kernels_propagates(patched):
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        patched(ValueError(_TRUST)).from_pretrained("repo")


def test_only_an_older_version_cached(patched, capsys):
    # kernels' resolver when the cache holds other versions of the kernel than the one transformers asks for.
    model = patched(ValueError("Version 2 not found, available versions: 1")).from_pretrained(
        "repo"
    )
    assert model.resets == 1
    assert "Load once online" in capsys.readouterr().out


def test_miss_already_being_handled_does_not_hide_a_new_error(patched):
    cls = patched(None)
    model = cls()

    def fails(*args, **kwargs):
        raise ValueError("unsupported kernels mode")

    try:
        raise ValueError(_MISS)
    except ValueError:
        token = model.set_use_kernels.__globals__["_DEFAULT_HUB_KERNELS"].set(True)
        try:
            with pytest.raises(ValueError, match = "unsupported kernels mode"):
                model.set_use_kernels.__globals__["_set_use_kernels_or_skip"](
                    fails, model, (True,), {}
                )
        finally:
            model.set_use_kernels.__globals__["_DEFAULT_HUB_KERNELS"].reset(token)
    assert model.resets == 0


def test_latest_version_mode_with_nothing_cached(patched):
    error = ValueError(
        "Cannot load the latest version of 'kernels-community/rotary': no numbered versions are available in "
        "the local cache. UNSTABLE_KERNELS_ALL_LATEST requires a numbered version."
    )
    assert patched(error).from_pretrained("repo").resets == 1


@pytest.mark.parametrize(
    "text",
    [
        "Cannot find a local snapshot for kernels-community/rotary (revision: main). When Hugging Face Hub is in "
        "offline mode the kernel must already be present in the local cache.",
        "Cannot resolve revision 'main' of 'kernels-community/rotary' to a commit: the ref is not in the local cache",
    ],
)
def test_uncached_named_revision(patched, text):
    assert patched(ValueError(text)).from_pretrained("repo").resets == 1


def test_explicit_none_is_the_default(patched):
    assert patched(ValueError(_MISS)).from_pretrained("repo", use_kernels = None).resets == 1


def test_chained_miss_is_found_and_named(patched, capsys):
    try:
        try:
            raise ValueError(_MISS)
        except ValueError as inner:
            raise RuntimeError("kernelize failed") from inner
    except RuntimeError as outer:
        error = outer
    assert patched(error).from_pretrained("repo").resets == 1
    assert "mamba-ssm" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs", [{"use_kernels": True}, {"kernel_config": object()}, {"kernels_mode": 1}]
)
def test_explicit_kernel_request_is_not_overridden(patched, kwargs):
    with pytest.raises(ValueError, match = "offline mode"):
        patched(ValueError(_MISS)).from_pretrained("repo", **kwargs)


def test_other_errors_propagate(patched):
    with pytest.raises(ValueError, match = "something else"):
        patched(ValueError("something else")).from_pretrained("repo")


def test_rekernelize_outside_a_load_still_raises(patched):
    # model.train() re-kernelizes through set_use_kernels; only a default load may skip kernels.
    model = patched(ValueError(_MISS))()
    with pytest.raises(ValueError, match = "offline mode"):
        model.set_use_kernels(True)
    assert model.resets == 0


def test_patch_is_idempotent_and_skipped_without_set_use_kernels(patched, monkeypatch):
    cls = patched(None)
    first = cls.from_pretrained.__func__
    exec_ns = cls.set_use_kernels.__globals__
    exec_ns["_patch_from_pretrained_offline_kernels"]()
    assert cls.from_pretrained.__func__ is first

    class Old:
        @classmethod
        def from_pretrained(cls):
            return cls()

    original = Old.from_pretrained.__func__
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(PreTrainedModel = Old))
    exec_ns["_patch_from_pretrained_offline_kernels"]()
    assert Old.from_pretrained.__func__ is original


def test_patches_installed_on_import_rope_fix_outermost():
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    calls = [
        n.value.func.id
        for n in tree.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
    ]
    kernels = calls.index("_patch_from_pretrained_offline_kernels")
    assert kernels < calls.index("_patch_from_pretrained_rope_fix")


def test_message_unencodable_on_stdout_still_returns_the_model(patched, monkeypatch):
    # A kernels cache path with non-ASCII characters, printed to a strict cp1252 stream (redirected Windows stdout).
    import io

    stream = io.TextIOWrapper(io.BytesIO(), encoding = "cp1252", errors = "strict")
    monkeypatch.setattr(sys, "stdout", stream)
    error = PermissionError("Permission denied: 'C:\\缓存\\kernels\\refs'")
    model = patched(_raised_in_kernels_package(error)).from_pretrained("repo")
    assert model.resets == 1
    stream.flush()
    assert b"Permission denied" in stream.buffer.getvalue()


def test_closed_stdout_still_returns_the_model(patched, monkeypatch):
    class Closed:
        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Closed())
    model = patched(ValueError(_MISS)).from_pretrained("repo", local_files_only = True)
    assert model.resets == 1


def test_closed_stdout_stream_still_returns_the_model(patched, monkeypatch):
    import io

    stream = io.StringIO()
    stream.close()
    monkeypatch.setattr(sys, "stdout", stream)
    model = patched(ValueError(_MISS)).from_pretrained("repo", local_files_only = True)
    assert model.resets == 1


def test_mode_switch_lookup_failure_after_a_default_load_keeps_the_model(patched, capsys):
    # The load's kernelize resolved; a trainer's later train(False) re-resolves the kernel for the inference mode
    # and that lookup fails (Windows RTX 5090: rate limited, then publisher trust unverifiable).
    cls = patched(None)
    model = cls.from_pretrained("repo")
    assert model._use_kernels and model.resets == 0
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    assert model.train(False) is model
    assert model.resets == 1 and not model._use_kernels
    # The inference kernel from the load is not put back behind the hook.
    assert model.norm._old_forward == "class" and "_kernel_repo" not in vars(model.norm)
    assert "continuing without Hub kernels" in capsys.readouterr().out
    model.train(True)  # kernels are off now: no further lookup
    assert model.resets == 1


def test_mode_switch_after_an_explicit_use_kernels_load_propagates(patched):
    cls = patched(None)
    model = cls.from_pretrained("repo", use_kernels = True)
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        model.train(False)


def test_mode_switch_error_outside_kernels_propagates(patched):
    cls = patched(None)
    model = cls.from_pretrained("repo")
    model.fail = RuntimeError("CUDA error: an illegal memory access was encountered")
    with pytest.raises(RuntimeError, match = "illegal memory access"):
        model.train(False)


def test_direct_mode_request_after_a_default_load_propagates(patched):
    # Only train() / eval() fall back; a caller's own set_use_kernels(True, mode = ...) keeps its error.
    cls = patched(None)
    model = cls.from_pretrained("repo")
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        model.set_use_kernels(True, mode = "training")


def test_mode_switch_fallback_keeps_a_forward_bound_after_the_load(patched):
    # Another library rebinding a kernelized layer's forward after the load keeps it when the lookup fails.
    cls = patched(None)
    model = cls.from_pretrained("repo")
    patched_forward = types.MethodType(lambda norm: "liger", model.norm)
    model.norm._old_forward = patched_forward
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    model.train(False)
    assert model.resets == 1 and model.norm._old_forward is patched_forward


def test_explicit_reenable_after_a_fallen_back_load_propagates(patched):
    # The load fell back; the caller's own later use_kernels = True is theirs, so train()'s lookup error raises.
    cls = patched(ValueError(_MISS))
    model = cls.from_pretrained("repo", local_files_only = True)
    model.fail = None
    model.set_use_kernels(True)
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        model.train(False)


def test_mode_switch_fallback_is_scoped_to_the_model_switching(patched):
    # A child loaded with use_kernels = True keeps its error inside a default-loaded parent's train().
    cls = patched(None)
    parent = cls.from_pretrained("repo")
    child = cls.from_pretrained("repo", use_kernels = True)
    child.fail = _raised_in_kernels_package(ValueError(_TRUST))
    parent.child = child
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        parent.train(False)


def test_hub_forwards_are_not_pickled_with_the_model(patched):
    cls = patched(None)
    model = cls.from_pretrained("repo")
    assert not any("hub_kernel" in key for key in vars(model))


def test_mode_switch_fallback_unbinds_a_kernel_the_reset_skipped(patched):
    # A kernel_condition false in training mode makes reset_kernels skip that layer, leaving the old kernel bound.
    cls = patched(None)
    model = cls.from_pretrained("repo")
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    old_kernel = model.norm._old_forward

    def reset_skipping_norm():
        model.resets += 1
        model._use_kernels = False
        model.norm._old_forward = old_kernel
        model.norm._kernel_repo = "kernels-community/rmsnorm"

    model.reset_kernels = reset_skipping_norm
    model.train(True)
    assert model.norm._old_forward() == "torch" and "_kernel_repo" not in vars(model.norm)


def test_mode_switch_after_another_kernelize_propagates(patched):
    # kernels.kernelize with another mapping after the load rebinds the layer: its errors are the caller's.
    cls = patched(None)
    model = cls.from_pretrained("repo")
    model.norm._old_forward = types.MethodType(lambda norm: "other kernel", model.norm)
    model.norm._kernel_repo = "someone/other-rmsnorm"
    model.fail = _raised_in_kernels_package(ValueError(_TRUST))
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        model.train(False)


def test_parent_mode_switch_with_a_kernelized_child_propagates(patched):
    # A child kernelized on its own keeps its kernel: the parent's failed lookup raises instead of resetting both.
    cls = patched(None)
    parent = cls.from_pretrained("repo")
    parent.child = cls.from_pretrained("repo", use_kernels = True)
    parent.modules = lambda: [parent, parent.norm, parent.child, parent.child.norm]
    parent.fail = _raised_in_kernels_package(ValueError(_TRUST))
    with pytest.raises(ValueError, match = "could not verify publisher trust"):
        parent.train(False)
    assert parent.child._use_kernels and "_kernel_repo" in vars(parent.child.norm)


def test_mode_switch_keeps_an_instance_forward_set_after_the_load(patched):
    # transformers >= 5.25 kernelizes a default load; a trainer's train() re-kernelizes and kernelize's fallback pops
    # every instance forward. One set after the load (Ulysses context parallel's Gated DeltaNet exchange) stays.
    cls = patched(None)
    model = cls.from_pretrained("repo")
    wrapper = types.MethodType(lambda norm: "cp exchange", model.norm)
    model.norm.forward = wrapper
    hub_kernel = model.norm._old_forward
    assert model.train(True) is model and model.resets == 0
    assert vars(model.norm)["forward"] is wrapper
    # The Hub kernel the switch rebound is not an override: it stays the switch's.
    assert model.norm._old_forward is not hub_kernel and model.norm._old_forward() == "kernel"
    assert vars(model.norm)["_kernel_repo"] == "kernels-community/rmsnorm"
    # Not recorded as the layer's Hub kernel either, so later switches keep it too.
    assert model.train(False).train(True) is model and vars(model.norm)["forward"] is wrapper


def _with_kernelize(cls, kernelize):
    """cls whose set_use_kernels runs kernelize(model, mode) behind the patched wrapper (the real helper)."""
    helper = cls.set_use_kernels.__globals__["_set_use_kernels_or_skip"]

    def set_use_kernels(
        self,
        use_kernels,
        kernel_config = None,
        mode = None,
        device_map = None,
    ):
        if use_kernels:
            self._use_kernels = True
            kernelize(self, mode or "inference")

    cls.set_use_kernels = lambda self, *a, **k: helper(set_use_kernels, self, a, k)
    return cls


def _kernel(norm, mode):
    return types.MethodType(lambda norm: f"kernel {mode}", norm)


def test_closure_override_on_a_kernel_forward_survives_every_switch(patched):
    # Ulysses wraps the layer's forward in a closure; with no accelerate hook the Hub kernel sits in forward.
    def kernelize(model, mode):
        vars(model.norm).pop("_old_forward", None)
        model.norm.forward = _kernel(model.norm, mode)
        model.norm._kernel_repo = f"repo {mode}"

    model = _with_kernelize(patched(None), kernelize).from_pretrained("repo")
    kernel = model.norm.forward

    def exchange(*args, **kwargs):
        return "cp " + kernel()

    model.norm.forward = exchange
    for mode in (True, False, True, False):
        assert model.train(mode) is model and vars(model.norm)["forward"] is exchange
        # The marker of the kernel the override replaced is dropped: no later switch reads it as another kernelize.
        assert "_kernel_repo" not in vars(model.norm)


def test_kernel_behind_a_hook_follows_the_mode_and_a_kept_override_is_not_one(patched):
    # Behind accelerate's hook kernelize binds _old_forward and leaves forward alone; training-only kernel.
    def kernelize(model, mode):
        if mode == "training":
            model.norm._old_forward = _kernel(model.norm, mode)
            model.norm._kernel_repo = "repo training"
        else:
            model.norm._old_forward = type(model.norm).forward.__get__(model.norm)
            vars(model.norm).pop("_kernel_repo", None)

    model = _with_kernelize(patched(None), kernelize).from_pretrained("repo")
    override = types.MethodType(lambda norm: "hook " + norm._old_forward(), model.norm)
    model.norm.forward = override
    for mode, out in (
        (True, "hook kernel training"),
        (False, "hook torch"),
        (True, "hook kernel training"),
    ):
        assert model.train(mode) is model and vars(model.norm)["forward"] is override
        assert model.norm.forward() == out


@pytest.mark.parametrize("outcome", ["fallback", "rebind", "offline"])
def test_mode_switch_keeps_private_function_override(patched, outcome):
    class Func(_Norm):
        kernel_layer_name = "rotary_pos_emb"

    left, right = Func(), Func()

    def kernelize(model, mode):
        model.norm._kernel_funcs = {"left": left, "right": right}
        for func in model.norm._kernel_funcs.values():
            if mode == "training" and outcome != "rebind":
                vars(func).pop("forward", None)
                vars(func).pop("_kernel_repo", None)
            else:
                func.forward = _kernel(func, mode)
                func._kernel_repo = f"repo {mode}"
        if mode == "training" and outcome == "offline":
            raise ValueError(_MISS)

    model = _with_kernelize(patched(None), kernelize).from_pretrained("repo")
    override = types.MethodType(lambda func: "custom", left)
    left.forward = override
    model.train()
    assert left.forward is override and left.forward() == "custom"
    assert "_kernel_repo" not in vars(left)
    assert right.forward() == ("kernel training" if outcome == "rebind" else "torch")
    if outcome == "offline":
        assert model.resets == 1
        return
    for mode in (False, True, False):
        assert model.train(mode) is model and left.forward is override
        assert "_kernel_repo" not in vars(left)
        if mode:
            assert right.forward() == ("kernel training" if outcome == "rebind" else "torch")
        else:
            assert right.forward() == "kernel inference"
    # An explicit kernel request still takes precedence.
    model.set_use_kernels(True)
    assert left.forward() == right.forward() == "kernel inference"
