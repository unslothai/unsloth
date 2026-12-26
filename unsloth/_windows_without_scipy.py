# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Stand-ins for SciPy, scikit-learn and Numba where they are not installed, for _USERS only. Unsloth Studio installs
them only when something needs more. Stdlib only: Studio loads this by path."""

import builtins
import copy
import functools
import importlib.machinery
import pkgutil
import sys
import threading
import types

# module ("pkg." = everything in it) -> what it may import from here when the real package cannot be imported.
_USERS = {
    "audiotools.core.loudness": ("scipy",),
    "data_designer.lazy_heavy_imports": ("scipy",),
    "diffusers": ("scipy",),
    "diffusers.schedulers": ("scipy",),
    "diffusers.schedulers.": ("scipy",),
    "peft.tuners.lora.config": ("scipy",),
    "peft.utils.loftq_utils": ("scipy",),
    "pyloudnorm.iirfilter": ("scipy",),
    "pystoi.utils": ("scipy",),
    "sentence_transformers.": ("scipy", "sklearn"),
    "whisper.timing": ("numba",),
}
# Only where Studio can install what they ask for.
_USERS_WITH_FETCH = {
    "audiotools.core.audio_signal": ("scipy", "librosa"),
    "audiotools.core.display": ("librosa",),
    "audiotools.core.util": ("librosa",),
}
_PIP_NAMES = {"sklearn": "scikit-learn"}
# Studio on Linux and macOS: installs a package, returns why it is still missing or None.
_fetch = None


def _real(name):
    problem = _fetch(name.partition(".")[0])
    if problem:
        raise ImportError(problem)
    return pkgutil.resolve_name(name)


class _OnDemand:
    """A function or class whose package is installed when it is first used."""

    def __init__(self, name):
        self.__name__ = self.__qualname__ = name

    def __call__(self, *args, **kwargs):
        return _real(self.__name__)(*args, **kwargs)

    def __getattr__(self, attribute):
        if attribute.startswith("_"):
            raise AttributeError(attribute)
        return getattr(_real(self.__name__), attribute)


def _not_here(name):
    if _fetch is not None:
        return _OnDemand(name)
    package = name.partition(".")[0]
    package = _PIP_NAMES.get(package, package)
    why = " on Windows because Smart App Control can refuse it" if sys.platform == "win32" else ""

    def use(*args, **kwargs):
        raise ImportError(
            f"{name} needs {package}, which Unsloth Studio does not install{why}. "
            f"To add it, run: pip install {package}"
        )

    use.__name__ = use.__qualname__ = name
    return use


class _StandIn(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _not_here(f"{self.__name__}.{name}")


@functools.lru_cache(maxsize = 4096)
def _beta_quantile(q, a, b):
    import mpmath

    if not 0.0 < q < 1.0:
        return q if q in (0.0, 1.0) else float("nan")

    def off(x):
        return mpmath.betainc(a, b, 0, x, regularized = True) - q

    with mpmath.workdps(30):
        return float(mpmath.findroot(off, (0.0, 1.0), solver = "anderson", tol = 1e-40, maxsteps = 200))


def _each(quantile):
    def ppf(q, *args):
        import numpy as np

        q = np.asarray(q)
        found = np.array([quantile(float(value), *args) for value in q.ravel()], dtype = q.dtype)
        return found.reshape(q.shape)[()]

    return ppf


def _normal_quantile(q):
    from statistics import NormalDist
    return NormalDist().inv_cdf(q)


class _Distribution:
    def __init__(self, draw):
        self._draw = draw

    def __call__(self, **values):
        frozen = _Distribution(functools.partial(self._draw, **values))
        frozen._draw(_generator(0), 1)
        return frozen

    def rvs(
        self,
        size = 1,
        random_state = None,
    ):
        return self._draw(_generator(random_state), size)


def _generator(state):
    import numpy as np
    if state is None:
        return np.random.mtrand._rand
    return np.random.RandomState(state) if isinstance(state, (int, np.integer)) else state


def _scale(scale):
    if not scale >= 0:
        raise ValueError(f"Domain error in arguments: scale is {scale}, and must not be negative")
    return scale


def _int64(drawn):
    """NumPy's older generator draws 32-bit integers on Windows, SciPy returns 64-bit ones."""
    import numpy as np
    return np.asarray(drawn, dtype = np.int64)[()]


def _lfilter(b, a, x):
    import numpy as np
    from torchaudio.functional import lfilter

    torch = sys.modules["torch"]
    b, a, x = (torch.from_numpy(np.array(value, dtype = np.float64)) for value in (b, a, x))
    return lfilter(x, a, b, clamp = False).numpy()


# _dtw_cpu is adapted from openai-whisper 20250625, whisper/timing.py (https://github.com/openai/whisper):
#
# MIT License
#
# Copyright (c) 2022 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
def _dtw_cpu(x):
    import numpy as np

    rows, columns = x.shape
    cost = np.full((rows + 1, columns + 1), np.inf, dtype = np.float32)
    trace = -np.ones((rows + 1, columns + 1), dtype = np.float32)
    cost[0, 0] = 0
    for diagonal in range(2, rows + columns + 1):
        i = np.arange(max(1, diagonal - columns), min(rows, diagonal - 1) + 1)
        j = diagonal - i
        both, up, left = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
        step = np.where((both < up) & (both < left), 0, np.where((up < both) & (up < left), 1, 2))
        cost[i, j] = x[i - 1, j - 1] + np.choose(step, (both, up, left))
        trace[i, j] = step
    return sys.modules["whisper.timing"].backtrace(trace)


def _quad(function, low, high, **limits):
    """`scipy.integrate.quad` for diffusers' LMS coefficients: polynomials, which eight Gauss points integrate exactly."""
    import numpy as np

    low, high = float(low), float(high)
    points, weights = np.polynomial.legendre.leggauss(8)
    points = (points + 1) / 2 * (high - low) + low
    total = sum(weight * float(function(point)) for weight, point in zip(weights, points))
    return total * (high - low) / 2, 0.0


def _build():
    scipy, stats, signal = (_StandIn(name) for name in ("scipy", "scipy.stats", "scipy.signal"))
    scipy.stats, scipy.signal = stats, signal
    signal.lfilter = _lfilter
    scipy.integrate = _StandIn("scipy.integrate")
    scipy.integrate.quad = _quad
    stats.beta = types.SimpleNamespace(ppf = _each(_beta_quantile))
    stats.norm = _Distribution(
        lambda rng, size, loc = 0, scale = 1: rng.standard_normal(size) * _scale(scale) + loc
    )
    stats.norm.ppf = _each(_normal_quantile)
    stats.uniform = _Distribution(
        lambda rng, size, loc = 0, scale = 1: rng.uniform(0.0, 1.0, size) * _scale(scale) + loc
    )
    stats.bernoulli = _Distribution(lambda rng, size, p: _int64(rng.binomial(1, p, size)))
    stats.binom = _Distribution(lambda rng, size, n, p: _int64(rng.binomial(n, p, size)))
    stats.poisson = _Distribution(lambda rng, size, mu: _int64(rng.poisson(mu, size)))

    numba = _StandIn("numba")
    numba.jit = lambda *args, **kwargs: args[0] if args else (lambda function: function)
    return {"scipy": scipy, "scipy.stats": stats, "scipy.signal": signal, "numba": numba}


_stand_ins = _build()


def _stand_in(name):
    return _stand_ins.get(name) or _stand_ins.setdefault(name, _StandIn(name))


def _import_for(packages):
    def import_or_stand_in(
        name,
        globals = None,
        locals = None,
        fromlist = (),
        level = 0,
    ):
        try:
            return builtins.__import__(name, globals, locals, fromlist, level)
        except ImportError:
            if level or name.partition(".")[0] not in packages:
                raise
        return _stand_in(name if fromlist else name.partition(".")[0])

    return import_or_stand_in


class _WithScipy:
    """diffusers.utils, reporting SciPy as there: the stand-ins count as SciPy."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    @staticmethod
    def is_scipy_available():
        return True


def _import_for_diffusers(
    name,
    globals = None,
    locals = None,
    fromlist = (),
    level = 0,
):
    module = _import_for(("scipy",))(name, globals, locals, fromlist, level)
    return _WithScipy(module) if level and "is_scipy_available" in (fromlist or ()) else module


def _import_for_peft(name, *args):
    """LoraConfig asks importlib whether SciPy is there before it accepts LoftQ."""
    module = builtins.__import__(name, *args)
    if name != "importlib":
        return module

    def find_spec(package):
        return True if package == "scipy" else module.util.find_spec(package)

    return types.SimpleNamespace(util = types.SimpleNamespace(find_spec = find_spec))


def _packages_for(name):
    return _USERS.get(name) or next(
        (needed for user, needed in _USERS.items() if user[-1] == "." and name.startswith(user)),
        _USERS["sentence_transformers."] if name == "sentence_transformers" else None,
    )


def _finish(name, module):
    if name == "whisper.timing" and module.numba is _stand_ins["numba"]:
        module.dtw_cpu = _dtw_cpu
    elif name == "peft.tuners.lora.config":
        module.__dict__["__builtins__"]["__import__"] = _import_for_peft
        if hasattr(module, "importlib"):
            module.importlib = _import_for_peft("importlib")
    elif name == "data_designer.lazy_heavy_imports":
        module.scipy = _import_for(("scipy",))("scipy")


class _Loader:
    """For one spec: the original loader may serve other modules too (pytest, a zip file), so it is never changed."""

    def __init__(self, spec, packages):
        self._spec, self._original, self._packages = spec, spec.loader, packages

    def __getattr__(self, attribute):
        return getattr(self._original, attribute)

    def __reduce__(self):  # Studio loads this file by path, so pickle could not find this class
        return copy.copy, (self._original,)

    def exec_module(self, module):
        if self._spec.loader is self:
            self._spec.loader = self._original
        if getattr(module, "__loader__", None) is self:
            module.__loader__ = self._original
        import_ = _import_for(self._packages)
        if module.__name__.partition(".")[0] == "diffusers":
            import_ = _import_for_diffusers
        # Also what the module's functions import later.
        module.__dict__["__builtins__"] = {
            **vars(builtins),
            "__import__": import_,
        }
        self._original.exec_module(module)
        _finish(module.__name__, module)


def _is_installed(package):
    if sys.modules.get(package, package) is None:  # leave_installed_ones_out
        return False
    spec = importlib.machinery.PathFinder.find_spec(package)
    return spec is not None and spec.origin is not None  # None: a folder that an uninstall left


class _Finder:
    unsloth_without_scipy = True

    def __init__(self):
        self._busy = threading.local()

    def fetch_with(self, fetch):
        global _fetch
        _fetch = fetch
        _USERS.update(_USERS_WITH_FETCH)

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        packages = _packages_for(name)
        if packages is None or getattr(self._busy, "name", None) == name:
            return None
        if sys.platform != "win32" and all(map(_is_installed, packages)):
            return None
        self._busy.name = name
        try:
            finders = list(sys.meta_path)
            for finder in finders[finders.index(self) + 1 :] if self in finders else ():
                find = getattr(finder, "find_spec", None)
                spec = find(name, path, target) if find is not None else None
                if spec is not None:
                    break
            else:
                return None
        finally:
            self._busy.name = None
        if hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec, packages)
        return spec


def leave_installed_ones_out():
    for name in ("scipy", "sklearn", "numba", "librosa"):
        sys.modules.setdefault(name, None)


def install(fetch = None):
    """Call before the packages above are imported. Safe to call again, also from a second copy of this file."""
    ours = [finder for finder in sys.meta_path if getattr(finder, "unsloth_without_scipy", False)]
    finder = ours[0] if ours else _Finder()
    if fetch is not None:
        finder.fetch_with(fetch)
    if ours:
        return False
    sys.meta_path.insert(0, finder)
    return True
