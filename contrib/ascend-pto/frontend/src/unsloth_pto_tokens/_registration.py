"""Admit only pinned registration-only callbacks during forward-only decoder replay."""

from pathlib import Path
import hashlib
import sys
import types

PINS = {
    "unsloth_zoo.fast_grad_params": (
        "_registration_hook",
        "60a82b184ee261186680cbc9b61810a4241a02dbd963c5240cd108a48047b2cb",
    ),
    "unsloth_zoo.tiling_registry": (
        "_bump_module_tree_version",
        "2d5066c3e893674072477664f3a63bb2dbcba79c2f7e4c8970906944f55947bb",
    ),
}
REGISTRIES = {
    "_global_parameter_registration_hooks": ("unsloth_zoo.fast_grad_params",),
    "_global_module_registration_hooks": (
        "unsloth_zoo.fast_grad_params",
        "unsloth_zoo.tiling_registry",
    ),
}


def pinned_callback(name):
    owner = sys.modules.get(name)
    attr, expected_sha = PINS[name]
    if owner is None or not getattr(owner, "__file__", None):
        return None
    path = Path(owner.__file__)
    src = path.read_bytes()
    if hashlib.sha256(src).hexdigest() != expected_sha:
        return None
    module = compile(src, str(path), "exec", dont_inherit = True)
    expected = next(
        c for c in module.co_consts if isinstance(c, types.CodeType) and c.co_name == attr
    )
    fn = getattr(owner, attr, None)
    if (
        type(fn) is not types.FunctionType
        or fn.__globals__ is not vars(owner)
        or fn.__code__ != expected
    ):
        return None
    return owner, attr, fn, fn.__code__


class RegistrationHooks:
    def __init__(self, module_api, names):
        self.module_api = module_api
        self.names = names
        self.snapshot = {}
        self.known = {}
        self.admitted = True
        # Standalone FastModel generation installs fast_grad_params even when
        # the training-only tiling registry has never been imported. Snapshot
        # this exact two-item variant separately from the full three-item set.
        compact = (
            len(getattr(module_api, "_global_parameter_registration_hooks", {})) == 1
            and len(getattr(module_api, "_global_module_registration_hooks", {})) == 1
        )
        for name in names:
            registry = getattr(module_api, name)
            if registry:
                allowed = REGISTRIES.get(name, ())
                if compact and name == "_global_module_registration_hooks":
                    allowed = ("unsloth_zoo.fast_grad_params",)
                if len(allowed) != len(registry):
                    self.admitted = False
                    return
                for source in allowed:
                    binding = pinned_callback(source)
                    if binding is None:
                        self.admitted = False
                        return
                    self.known[source] = binding
                expected = {self.known[source][2] for source in allowed}
                if {id(v) for v in registry.values()} != {id(v) for v in expected}:
                    self.admitted = False
                    return
            self.snapshot[name] = registry, tuple(registry.items())

    def valid(self):
        if not self.admitted:
            return False
        for owner, attr, fn, code in self.known.values():
            if getattr(owner, attr) is not fn or fn.__code__ is not code:
                return False
        for name, (original, entries) in self.snapshot.items():
            registry = getattr(self.module_api, name)
            if registry is not original or len(registry) != len(entries):
                return False
            if any(registry.get(key) is not fn for key, fn in entries):
                return False
        return True
