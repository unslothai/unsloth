# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib
import importlib.util
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "unsloth" / "_windows_without_scipy.py"

# The packages are absent, as after an install of Studio.
WITHOUT = f"""
    import importlib.machinery, importlib.util, sys
    find = importlib.machinery.PathFinder.find_spec
    gone = ("scipy", "sklearn", "numba", "librosa")
    importlib.machinery.PathFinder.find_spec = staticmethod(
        lambda name, path = None, target = None: None if name.partition(".")[0] in gone else find(name, path, target)
    )
    spec = importlib.util.spec_from_file_location("stand_ins", {str(MODULE)!r})
    stand_ins = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stand_ins)
    sys.meta_path.insert(0, stand_ins._Finder())
"""


def _run(code):
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(WITHOUT) + textwrap.dedent(code)],
        capture_output = True,
        text = True,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


@pytest.fixture
def stand_ins():
    spec = importlib.util.spec_from_file_location("stand_ins_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def meta_path(monkeypatch):
    """Without the finder that an earlier `import unsloth` left."""
    others = [f for f in sys.meta_path if not getattr(f, "unsloth_without_scipy", False)]
    monkeypatch.setattr(sys, "meta_path", others)
    return others


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_a_second_copy_adds_nothing(stand_ins, meta_path, monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    before = len(meta_path)
    assert stand_ins.install()
    assert not stand_ins.install()
    assert len(meta_path) == before + 1


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_where_the_packages_are_installed_nothing_changes(stand_ins, monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(stand_ins._USERS, "json.tool", ("html", "email"))
    finder = stand_ins._Finder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    assert finder.find_spec("json.tool", importlib.import_module("json").__path__) is None
    monkeypatch.setitem(stand_ins._USERS, "json.tool", ("html", "no_such_package"))
    spec = finder.find_spec("json.tool", importlib.import_module("json").__path__)
    assert isinstance(spec.loader, stand_ins._Loader)


def test_a_folder_that_an_uninstall_left_is_not_a_package(stand_ins, monkeypatch, tmp_path):
    (tmp_path / "left_behind").mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    assert not stand_ins._is_installed("left_behind") and stand_ins._is_installed("json")


def test_studio_installs_what_a_stand_in_lacks_at_its_first_use(stand_ins, meta_path, monkeypatch):
    """Another copy of the file may have been first, as when `import unsloth` ran before Studio's call."""
    stand_ins.install()
    asked = []

    def fetch(name):
        asked.append(name)
        real = types.ModuleType("scipy.sparse")
        real.coo_matrix = lambda value: ("real", value)
        real.coo_matrix.rvs = "real rvs"
        monkeypatch.setitem(sys.modules, "scipy", types.ModuleType("scipy"))
        monkeypatch.setitem(sys.modules, "scipy.sparse", real)
        sys.modules["scipy"].sparse = real

    spec = importlib.util.spec_from_file_location("second_copy", MODULE)
    second = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(second)
    assert not second.install(fetch)
    coo_matrix = stand_ins._stand_in("scipy.sparse").coo_matrix
    assert not hasattr(coo_matrix, "__wrapped__") and asked == []
    assert coo_matrix(3) == ("real", 3) and coo_matrix.rvs == "real rvs"
    assert set(asked) == {"scipy"}


def test_studio_says_why_it_could_not_install(stand_ins, meta_path):
    stand_ins.install(lambda name: f"no network, run: pip install {name}")
    with pytest.raises(ImportError, match = "no network, run: pip install sklearn"):
        stand_ins._stand_in("sklearn.metrics").ndcg_score([1], [1])


def test_wrong_scale_raises_as_in_scipy(stand_ins):
    stats = stand_ins._stand_ins["scipy.stats"]
    for kind in (stats.norm, stats.uniform):
        with pytest.raises(ValueError):
            kind(loc = 0, scale = -1)


def test_beta_and_normal_quantiles_are_scipys(stand_ins):
    stats = pytest.importorskip("scipy.stats")
    ours = stand_ins._stand_ins["scipy.stats"]
    for steps in (1, 4, 28, 50, 1000):
        for q in 1 - np.linspace(0, 1, steps):
            assert abs(ours.beta.ppf(q, 0.6, 0.6) - stats.beta.ppf(q, 0.6, 0.6)) < 1e-14
    torch = pytest.importorskip("torch")
    for steps in (3, 9, 129):
        q = torch.linspace(0.9677083, 0.5, steps)[:-1]
        np.testing.assert_allclose(ours.norm.ppf(q), stats.norm.ppf(q), rtol = 0, atol = 1e-14)


@pytest.mark.parametrize(
    "name, values",
    [
        ("norm", {"loc": 3.0, "scale": 2.5}),
        ("uniform", {"loc": -1.0, "scale": 4.0}),
        ("bernoulli", {"p": 0.3}),
        ("binom", {"n": 10, "p": 0.4}),
        ("poisson", {"mu": 6.0}),
    ],
)
def test_random_draws_are_scipys(stand_ins, name, values):
    stats = pytest.importorskip("scipy.stats")
    ours = getattr(stand_ins._stand_ins["scipy.stats"], name)
    for state in (7, np.random.RandomState(7), np.random.default_rng(7)):
        again = 7 if state == 7 else type(state)
        mine = ours(**values).rvs(size = 1000, random_state = state)
        state = {7: 7, np.random.RandomState: np.random.RandomState(7)}.get(
            again, np.random.default_rng(7)
        )
        real = getattr(stats, name)(**values).rvs(size = 1000, random_state = state)
        assert mine.dtype == real.dtype
        np.testing.assert_array_equal(mine, real)


def test_wrong_values_are_refused_at_once(stand_ins):
    with pytest.raises(Exception):
        stand_ins._stand_ins["scipy.stats"].norm(mean = 1)


def test_the_old_lms_schedulers_integral_is_scipys(stand_ins):
    integrate = pytest.importorskip("scipy.integrate")
    sigmas = np.geomspace(14.6, 0.03, 20)
    for t in range(3, 19):

        def slope(tau):
            return np.prod([(tau - sigmas[t - k]) / (sigmas[t] - sigmas[t - k]) for k in (1, 2, 3)])

        ours = stand_ins._stand_ins["scipy"].integrate.quad(
            slope, sigmas[t], sigmas[t + 1], epsrel = 1e-4
        )
        assert abs(ours[0] - integrate.quad(slope, sigmas[t], sigmas[t + 1])[0]) < 1e-12


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 24000, 44100, 48000])
def test_the_loudness_filter_is_scipys(stand_ins, rate):
    signal = pytest.importorskip("scipy.signal")
    pytest.importorskip("torchaudio")
    b, a = signal.butter(2, 38.0 / (rate / 2), "high")
    x = np.random.default_rng(0).standard_normal(rate * 10)
    ours = stand_ins._stand_ins["scipy.signal"].lfilter(b, a, x)
    assert np.abs(ours - signal.lfilter(b, a, x)).max() < 1e-11


def test_word_timing_paths_are_whispers(stand_ins):
    timing = pytest.importorskip("whisper.timing")
    rng = np.random.default_rng(0)
    for rows, columns in ((1, 1), (1, 40), (30, 1), (7, 50), (60, 700), (200, 1500)):
        for x in (
            rng.standard_normal((rows, columns)),
            rng.integers(0, 3, (rows, columns)).astype(float),
        ):
            np.testing.assert_array_equal(stand_ins._dtw_cpu(x), timing.dtw_cpu(x))


def test_the_rest_says_what_to_install(stand_ins):
    for call in (
        stand_ins._stand_in("sklearn.metrics").roc_curve,
        stand_ins._stand_ins["scipy"].optimize,
    ):
        with pytest.raises(ImportError, match = "pip install (scikit-learn|scipy)"):
            call()


def test_beta_sigmas_without_scipy():
    pytest.importorskip("diffusers")
    _run("""
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.utils import is_scipy_available
        assert not is_scipy_available()
        scheduler = FlowMatchEulerDiscreteScheduler(use_beta_sigmas = True)
        scheduler.set_timesteps(8)
        assert len(scheduler.sigmas) == 9
        import diffusers
        old = diffusers.LMSDiscreteScheduler(use_beta_sigmas = False)
        old.set_timesteps(8)
        assert abs(old.get_lms_coefficient(1, 3, 0) - (old.sigmas[4] - old.sigmas[3])) < 1e-5
        assert "scipy" not in sys.modules
    """)


def test_with_smart_app_control_on_studio_never_loads_an_installed_one():
    pytest.importorskip("scipy")
    pytest.importorskip("diffusers")
    code = f"""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("stand_ins", {str(MODULE)!r})
        stand_ins = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stand_ins)
        sys.meta_path.insert(0, stand_ins._Finder())
        stand_ins.leave_installed_ones_out()
        from transformers.utils import is_scipy_available, is_sklearn_available
        assert not is_scipy_available() and not is_sklearn_available()
        import transformers.trainer, transformers.generation.candidate_generator
        from diffusers import FlowMatchEulerDiscreteScheduler
        FlowMatchEulerDiscreteScheduler(use_beta_sigmas = True).set_timesteps(8)
        assert not [name for name in sys.modules if name.startswith(("scipy.", "sklearn."))]
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-3000:]


def test_loftq_and_embeddings_without_scipy():
    pytest.importorskip("peft")
    _run("""
        from peft import LoraConfig
        LoraConfig(init_lora_weights = "loftq", loftq_config = {"loftq_bits": 4})
        from peft.utils import loftq_utils
        if hasattr(loftq_utils, "NFQuantizer"):  # PEFT 0.22 no longer has it
            assert loftq_utils.NFQuantizer.create_normal_map(num_bits = 4).shape == (16,)
        if importlib.util.find_spec("sentence_transformers"):
            import torch
            from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, util
            assert util.cos_sim(torch.ones(2, 3), torch.ones(2, 3)).shape == (2, 2)
        try:
            import scipy
        except ImportError:
            pass
        else:
            raise SystemExit("everyone else must still find scipy missing")
    """)


@pytest.mark.parametrize("package", ["whisper", "pyloudnorm", "dac"])
def test_the_audio_packages_import_without_them(package):
    pytest.importorskip(package)
    _run(f"import {package}")


def test_everyone_else_gets_the_real_package(stand_ins, monkeypatch):
    signal = pytest.importorskip("scipy.signal")
    pytest.importorskip("pyloudnorm")
    monkeypatch.setattr(sys, "meta_path", [stand_ins._Finder(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "pyloudnorm.iirfilter")
    module = importlib.import_module("pyloudnorm.iirfilter")
    assert module.scipy.signal is signal
    assert not isinstance(module.__loader__, stand_ins._Loader)
