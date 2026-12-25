# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fsspec before 2026.6.0 (CVE-2026-104851) renders the templates of a "reference" file as plain Jinja2, so such a
file runs code, and a dataset card can name one. This renders them in Jinja2's sandbox, as the fixed fsspec does.
Stdlib only and loads nothing: Studio and the export runner load this file by path."""

import functools
import itertools
import json
import re
import sys

MODULE = "fsspec.implementations.reference"
FIXED = (2026, 6, 0)
_MARK = "_unsloth_reference_guard"
# What str.format takes as a bare name, so also "a-b": no attribute, index, conversion or format.
_NAME = re.compile(r"\{\{\s*([^{}.\[!:]+?)\s*\}\}")


def _is_fixed(version):
    found = re.match(r"(\d{4})\.(\d+)\.(\d+)", str(version or ""))
    return found is not None and tuple(map(int, found.groups())) >= FIXED


def _sandbox():
    from jinja2.sandbox import SandboxedEnvironment

    environment = SandboxedEnvironment()
    # Older Jinja2 releases let these reach past the sandbox, and no reference file needs them.
    environment.filters.pop("attr", None)
    for name in ("cycler", "joiner", "lipsum", "namespace"):
        environment.globals.pop(name, None)
    return environment


def _process_references1(
    self,
    references,
    template_overrides = None,
):
    self.references = {}
    self._process_templates(references.get("templates", {}))
    # Thousands of entries share a few URLs, and Jinja2 compiles each one it is given.
    render = functools.lru_cache(1000)(functools.partial(_url, self))
    for key, value in references.get("refs", {}).items():
        if isinstance(value, dict):
            value = json.dumps(value)
        elif not isinstance(value, str) and self.templates and "{{" in value[0]:
            value = [render(value[0]), *value[1:3]]
        self.references[key] = value
    self.references.update(self._process_gen(references.get("gen", [])))


def _url(self, url):
    if not self.simple_templates:
        return _sandbox().from_string(url).render(**self.templates)
    # Not str.format as in fsspec: a format field can read the attributes of what it is given.
    return _NAME.sub(lambda found: str(self.templates[found[1]]), url)


def _process_templates(self, templates):
    self.templates = {}
    if self.template_overrides is not None:
        templates.update(self.template_overrides)
    for key, value in templates.items():
        self.templates[key] = _callable(value) if "{{" in value else value


def _callable(source):
    template = _sandbox().from_string(source)
    return lambda **values: template.render(**values)


def _process_gen(self, gens):
    out = {}
    for gen in gens:
        if ("offset" in gen) ^ ("length" in gen):
            raise ValueError(
                "Both 'offset' and 'length' are required for a "
                "reference generator entry if either is provided."
            )
        dimensions = {
            name: values
            if isinstance(values, list)
            else range(values.get("start", 0), values["stop"], values.get("step", 1))
            for name, values in gen["dimensions"].items()
        }
        environment = _sandbox()
        fields = ("key", "url", "offset", "length") if "offset" in gen else ("key", "url")
        templates = [environment.from_string(gen[field]) for field in fields]
        for values in itertools.product(*dimensions.values()):
            names = dict(zip(dimensions, values))
            key, url, *span = (t.render(**names, **self.templates) for t in templates)
            out[key] = [url, *map(int, span)]
    return out


def _patch(module):
    file_system = getattr(module, "ReferenceFileSystem", None)
    if file_system is None or getattr(file_system, _MARK, False):
        return
    if _is_fixed(getattr(sys.modules.get("fsspec"), "__version__", "")):
        return
    replacements = (_process_references1, _process_templates, _process_gen)
    # A layout without these methods is one this file does not know: leave it alone.
    if all(callable(getattr(file_system, f.__name__, None)) for f in replacements):
        for function in replacements:
            setattr(file_system, function.__name__, function)
        setattr(file_system, _MARK, True)


class _Loader:
    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        # Hand the module back first: neither pickle nor copy can take this class.
        module.__spec__.loader = module.__loader__ = self.loader
        self.loader.exec_module(module)
        _patch(module)


class _Finder:
    """Waits for the first use: almost nobody opens a reference file, and importing it loads NumPy."""

    _unsloth_fsspec_reference = True

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if name != MODULE:
            return None
        # sys.meta_path stays as it is meanwhile: another thread may be going through it.
        others = (f for f in tuple(sys.meta_path) if f is not self and hasattr(f, "find_spec"))
        specs = (finder.find_spec(name, path, target) for finder in others)
        spec = next((spec for spec in specs if spec is not None), None)
        if spec is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    """Safe to call again, also from a second copy of this file."""
    module = sys.modules.get(MODULE)
    if module is not None:
        _patch(module)
    elif not any(getattr(finder, "_unsloth_fsspec_reference", False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
