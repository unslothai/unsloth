# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import types
from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_vae_oom as O  # noqa: E402
from core.inference import diffusion_vae_rows as R  # noqa: E402

ENV = "UNSLOTH_DIFFUSION_VAE_ROW_DECODE"


class _FakeOOM(RuntimeError):
    def __init__(self):
        super().__init__("CUDA out of memory. Tried to allocate 2.00 GiB")


class _QwenVaeStub(torch.nn.Module):
    spatial_compression_ratio = 16

    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Conv2d(4, 3, 1).to(torch.bfloat16)
        self.use_tiling = False
        self.use_slicing = False
        self.calls = []
        self.oom_on_call = None

    def enable_tiling(self):
        self.use_tiling = True

    def clear_cache(self):
        pass

    def _decode(
        self,
        z,
        return_dict = True,
    ):
        self.calls.append(int(z.shape[0]))
        if self.oom_on_call is not None and len(self.calls) == self.oom_on_call:
            raise _FakeOOM()
        out = z[:, :3].repeat_interleave(2, -1).repeat_interleave(2, -2) * 2 + 1
        return (out,)

    def decode(
        self,
        z,
        return_dict = True,
    ):
        if self.use_slicing and z.shape[0] > 1:
            dec = torch.cat([self._decode(s)[0] for s in z.split(1)])
        else:
            dec = self._decode(z)[0]
        if not return_dict:
            return (dec,)
        from diffusers.models.autoencoders.vae import DecoderOutput

        return DecoderOutput(sample = dec)


def _named(name):
    return type(name, (_QwenVaeStub,), {})()


def _vae(name = "AutoencoderKLQwenImage21"):
    vae = _named(name)
    assert O.install(vae)
    return vae


def _z(b, side = 8):
    return torch.arange(b * 16 * side * side, dtype = torch.float32).reshape(b, 16, 1, side, side)


def _expect(z):
    return z[:, :3].repeat_interleave(2, -1).repeat_interleave(2, -2) * 2 + 1


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.delenv(O.OOM_RETRY_ENV, raising = False)
    _set_free(monkeypatch, 1)
    try:
        import diffusers.models.autoencoders.vae  # noqa: F401
    except ImportError:
        # Backend CI has no diffusers: stand in for the one class decode_rows builds.
        @dataclass
        class DecoderOutput:
            sample: object

        mod = types.ModuleType("diffusers.models.autoencoders.vae")
        mod.DecoderOutput = DecoderOutput
        for name in ("diffusers", "diffusers.models", "diffusers.models.autoencoders"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, mod.__name__, mod)


def _set_free(monkeypatch, rows):
    """Free memory that fits ``rows`` rows at 75% (None: no reading, as off CUDA)."""
    monkeypatch.setattr(
        R,
        "_free",
        lambda vae, z: None if rows is None else ((rows * R.row_mib(vae, z) + 1) / 0.75, 1.0),
    )


@pytest.mark.parametrize("name", ["AutoencoderKLQwenImage21", "AutoencoderKLQwenImage"])
def test_four_rows_decode_one_at_a_time_in_order(name):
    vae = _vae(name)
    z = _z(4, side = 32)
    out = vae.decode(z).sample
    assert vae.calls == [1, 1, 1, 1]
    assert torch.equal(out, _expect(z))


def test_rows_equal_solo_decodes_and_return_dict_false():
    vae = _vae()
    z = _z(3, side = 32)
    out = vae.decode(z, return_dict = False)
    assert isinstance(out, tuple) and len(out) == 1
    vae.calls.clear()
    solo = [vae.decode(z[i : i + 1], False)[0] for i in range(3)]
    assert vae.calls == [1, 1, 1]
    for i in range(3):
        assert torch.equal(out[0][i : i + 1], solo[i])


def test_one_image_is_untouched():
    vae = _vae()
    z = _z(1, side = 64)
    out = vae.decode(z).sample
    assert vae.calls == [1]
    assert torch.equal(out, _expect(z))
    assert "_unsloth_vae_rows_stats" not in vae.__dict__


def test_kill_switch_keeps_the_batched_call(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    vae = _vae()
    z = _z(4, side = 32)
    assert torch.equal(vae.decode(z).sample, _expect(z))
    assert vae.calls == [4]


def test_batch_that_fits_stays_one_call(monkeypatch):
    _set_free(monkeypatch, 4)
    vae = _vae()
    z = _z(4, side = 32)
    assert torch.equal(vae.decode(z).sample, _expect(z))
    assert vae.calls == [4]
    assert "_unsloth_vae_rows_stats" not in vae.__dict__


def test_partial_fit_decodes_in_the_largest_chunks(monkeypatch):
    _set_free(monkeypatch, 2)
    vae = _vae()
    z = _z(5, side = 32)
    assert torch.equal(vae.decode(z).sample, _expect(z))
    assert vae.calls == [2, 2, 1]


def test_batch_inside_the_margin_stays_one_call(monkeypatch):
    vae = _vae()
    z = _z(4, side = 32)
    one = R.row_mib(vae, z)
    monkeypatch.setattr(R, "_free", lambda vae, z: (4 * one + 1, 1.0))
    vae.decode(z)
    assert vae.calls == [4]


def test_no_free_reading_keeps_one_call(monkeypatch):
    _set_free(monkeypatch, None)
    vae = _vae()
    vae.decode(_z(4, side = 32))
    assert vae.calls == [4]


def test_other_classes_and_sliced_vaes_unchanged():
    other = _vae("AutoencoderKLWan")
    other.decode(_z(4, side = 32))
    assert other.calls == [4]
    sliced = _vae()
    sliced.use_slicing = True
    sliced.decode(_z(4, side = 32))
    assert sliced.calls == [1, 1, 1, 1]  # the VAE's own slicing, not a second loop
    assert "_unsloth_vae_rows_stats" not in sliced.__dict__


def test_engagement_counted():
    vae = _vae()
    vae.decode(_z(4, side = 32))
    vae.decode(_z(2, side = 32))
    assert vae.__dict__["_unsloth_vae_rows_stats"] == {"calls": 2, "rows": 6, "chunks": 6}


def test_oom_on_one_row_retries_that_row_tiled():
    vae = _vae()
    vae.oom_on_call = 3  # row 2 OOMs once, the ladder retries it
    z = _z(4, side = 32)
    out = vae.decode(z).sample
    assert torch.equal(out, _expect(z))
    assert all(c == 1 for c in vae.calls)
    assert len(vae.calls) >= 5
    assert vae.use_tiling is False


def test_oom_on_every_row_frees_the_card_once_and_restores_once(monkeypatch):
    """One recovery scope spans the chunks: a later chunk's OOM reuses the freed card instead of restoring the
    whole pipeline after each chunk and freeing it again."""
    sessions: list = []
    real = O.DecodeSession

    class _Counting(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.restores = 0
            sessions.append(self)

        def restore(self, *a, **kw):
            self.restores += 1
            return super().restore(*a, **kw)

    monkeypatch.setattr(O, "DecodeSession", _Counting)
    vae = _vae()
    seen = {"n": 0}
    base = type(vae)._decode

    def _decode(
        self,
        z,
        return_dict = True,
    ):
        seen["n"] += 1
        if seen["n"] in (1, 3):
            self.calls.append(int(z.shape[0]))
            raise _FakeOOM()
        return base(self, z, return_dict)

    monkeypatch.setattr(type(vae), "_decode", _decode)
    O.uninstall(vae)
    assert O.install(vae)
    z = _z(2, side = 32)
    out = vae.decode(z).sample
    assert torch.equal(out, _expect(z))
    assert len(sessions) == 1
    assert sessions[0].restores == 1
    assert O._scope_session(vae) is None


def test_free_memory_dropping_mid_batch_keeps_the_chosen_chunks(monkeypatch):
    """Each chunk decodes inside the batch's scope: it never re-reads free memory and re-splits (which
    double-counted the rows)."""
    vae = _vae()
    z = _z(4, side = 32)
    one = R.row_mib(vae, z[:1])
    reads = {"n": 0}

    def _free(vae, zz):
        reads["n"] += 1
        rows = 2 if reads["n"] == 1 else 1
        return ((rows * one + 1) / 0.75, 1.0)

    monkeypatch.setattr(R, "_free", _free)
    out = vae.decode(z).sample
    assert torch.equal(out, _expect(z))
    assert vae.calls == [2, 2]
    assert vae.__dict__["_unsloth_vae_rows_stats"] == {"calls": 1, "rows": 4, "chunks": 2}


def _strix(
    monkeypatch,
    integrated = True,
    arch = "gfx1151",
    prop = "gcnArchName",
):
    from core.inference import host_pinning

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device = None: integrated)
    props = types.SimpleNamespace(**{prop: arch})
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)
    real = R._one_per_call

    class _Z:
        device = types.SimpleNamespace(type = "cuda", index = 0)

    monkeypatch.setattr(R, "_one_per_call", lambda vae, z: real(vae, _Z))


@pytest.mark.parametrize("name", sorted(R.SHARED_MEMORY_CLASSES))
def test_shared_memory_card_decodes_one_picture_per_call_with_room_to_spare(monkeypatch, name):
    _strix(monkeypatch)
    _set_free(monkeypatch, 100)
    vae = _vae(name)
    z = _z(4)
    assert torch.equal(vae.decode(z).sample, _expect(z))
    assert vae.calls == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "name,kw,env",
    [
        ("AutoencoderKLFlux2", {"integrated": False}, None),
        ("AutoencoderKLFlux2", {"arch": "gfx1150"}, None),  # another APU: not measured
        ("AutoencoderKLFlux2", {}, "batch"),
        ("AutoencoderKLFlux2", {}, "0"),
        ("AutoencoderKLHunyuanImage", {}, None),  # not measured on such a card
    ],
)
def test_everything_else_keeps_one_call_while_the_batch_fits(monkeypatch, name, kw, env):
    _strix(monkeypatch, **kw)
    _set_free(monkeypatch, 100)
    if env is not None:
        monkeypatch.setenv(ENV, env)
    vae = _vae(name)
    z = _z(4)
    assert torch.equal(vae.decode(z).sample, _expect(z))
    assert vae.calls == [4]


def test_batch_switch_still_splits_what_does_not_fit(monkeypatch):
    _strix(monkeypatch)
    monkeypatch.setenv(ENV, "batch")
    vae = _vae("AutoencoderKLQwenImage")
    vae.decode(_z(4, side = 32))
    assert vae.calls == [1, 1, 1, 1]


@pytest.mark.parametrize("name", sorted(R.SHARED_MEMORY_CLASSES))
def test_shared_memory_card_recovers_an_oom_on_the_third_picture(monkeypatch, name):
    _strix(monkeypatch)
    _set_free(monkeypatch, 100)
    vae = _vae(name)
    vae.oom_on_call = 3
    z = _z(4)
    assert torch.equal(vae.decode(z).sample, _expect(z))
    assert vae.calls == [1] * 5
    assert vae.use_tiling is False


@pytest.mark.parametrize("prop", ["gcn_arch_name", "arch_name", "gfx_arch_name"])
def test_other_rocm_wheels_name_the_card_differently(monkeypatch, prop):
    _strix(monkeypatch, arch = "gfx1151:sramecc-:xnack-", prop = prop)
    _set_free(monkeypatch, 100)
    vae = _vae("AutoencoderKLFlux2")
    vae.decode(_z(4))
    assert vae.calls == [1, 1, 1, 1]
