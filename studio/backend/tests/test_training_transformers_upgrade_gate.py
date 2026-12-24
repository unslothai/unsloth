# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Train tab's upgrade preflight must catch a model_type the installed transformers lacks."""

import asyncio
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

MODEL = "unsloth/Muse-Glimmer-30B-unsloth-bnb-4bit"
UPGRADE = {
    "model_type": "muse_glimmer",
    "pypi_version": "5.15.0",
    "supported_in_pypi": True,
    "supported_in_main": True,
}


def _route():
    pytest.importorskip("fastapi", reason = "inference stack not installed")
    return pytest.importorskip("routes.inference", reason = "inference stack not installed")


def _stub(
    monkeypatch,
    *,
    upgrade = None,
    latest_tier = False,
    trust_remote_code = False,
    tokenizer_only_remote_code = False,
    inspected = None,
):
    """Answers only the three preflights; inspected records each target, to check which copy was read."""
    inf_mod = _route()
    import utils.transformers_latest as latest_mod
    import utils.transformers_version as tv

    def _record(target):
        if inspected is not None:
            inspected.append(target)

    def _trust_remote_code(target, *args, **kwargs):
        _record(target)
        return trust_remote_code

    def _check_upgrade(target, *args, **kwargs):
        _record(target)
        return upgrade

    def _latest_tier(target, *args, **kwargs):
        _record(target)
        return latest_tier

    monkeypatch.setattr(inf_mod, "_requires_trust_remote_code_for_model", _trust_remote_code)
    monkeypatch.setattr(
        inf_mod, "_hf_offline_if_unreachable", lambda: __import__("contextlib").nullcontext()
    )
    monkeypatch.setattr(latest_mod, "check_upgrade_for_model", _check_upgrade)
    monkeypatch.setattr(tv, "latest_tier_active_for", _latest_tier)
    monkeypatch.setattr(tv, "_remote_lora_base", lambda *a, **kw: None)
    config = {"model_type": "muse_glimmer", "num_experts": 64}
    if trust_remote_code and not tokenizer_only_remote_code:
        config["auto_map"] = {"AutoConfig": "configuration_muse.MuseConfig"}
    monkeypatch.setattr(tv, "_load_config_json", lambda *a, **kw: config)
    monkeypatch.setattr(
        "utils.models.model_config.get_base_model_from_lora_identifier", lambda *a, **k: None
    )
    return inf_mod


def _call(
    inf_mod,
    model = MODEL,
    hf_token = None,
    **fields,
):
    from models.inference import TransformersUpgradeCheckRequest
    return asyncio.run(
        inf_mod.check_transformers_upgrade_route(
            TransformersUpgradeCheckRequest(model_name = model, hf_token = hf_token, **fields),
            "tester",
        )
    )


def test_installable_upgrade_is_reported_with_its_version(monkeypatch):
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE)
    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is True
    assert response.transformers_upgrade.model_type == "muse_glimmer"
    assert response.transformers_upgrade.pypi_version == "5.15.0"
    # The install lands the model on the latest sidecar, and that sidecar trains 16-bit.
    assert response.forces_16bit is True
    assert response.latest_tier_active is False


def test_main_installable_upgrade_claims_16bit(monkeypatch):
    # Installing transformers main lands the model on the same 16-bit sidecar.
    inf_mod = _stub(
        monkeypatch,
        upgrade = {**UPGRADE, "supported_in_pypi": False, "main_version": "5.16.0.dev0"},
    )
    assert _call(inf_mod).forces_16bit is True


def test_dev_only_upgrade_does_not_claim_16bit(monkeypatch):
    # Main's version unknown: nothing can be installed, so nothing about the run changes.
    inf_mod = _stub(
        monkeypatch,
        upgrade = {**UPGRADE, "supported_in_pypi": False},
    )
    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is True
    assert response.forces_16bit is False


def test_already_routed_model_reports_16bit_without_an_upgrade(monkeypatch):
    # Provisioned sidecar: still no 4-bit, or the preview understates VRAM.
    inf_mod = _stub(monkeypatch, upgrade = None, latest_tier = True)
    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is False
    assert response.transformers_upgrade is None
    assert response.latest_tier_active is True
    assert response.forces_16bit is True


def test_supported_model_needs_nothing(monkeypatch):
    inf_mod = _stub(monkeypatch, upgrade = None, latest_tier = False)
    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is False
    assert response.forces_16bit is False
    assert response.model_name == MODEL


def test_custom_code_fallback_is_reported(monkeypatch):
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE, trust_remote_code = True)
    response = _call(inf_mod)
    assert response.requires_trust_remote_code is True
    assert response.custom_code_fallback is True


def test_tokenizer_only_custom_code_is_no_fallback(monkeypatch):
    inf_mod = _stub(
        monkeypatch, upgrade = UPGRADE, trust_remote_code = True, tokenizer_only_remote_code = True
    )
    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is True
    assert response.custom_code_fallback is False
    assert response.forces_16bit is True
    assert response.requires_trust_remote_code is True


def test_custom_config_on_a_sub_config_keeps_the_fallback(monkeypatch):
    inf_mod = _stub(
        monkeypatch, upgrade = UPGRADE, trust_remote_code = True, tokenizer_only_remote_code = True
    )
    import utils.transformers_version as tv

    config = {
        "model_type": "muse_glimmer",
        "text_config": {"auto_map": {"AutoConfig": "configuration_muse.MuseTextConfig"}},
    }
    monkeypatch.setattr(tv, "_load_config_json", lambda *a, **kw: config)
    assert _call(inf_mod).custom_code_fallback is True


def test_adapter_without_config_is_judged_by_its_base(monkeypatch):
    inf_mod = _stub(
        monkeypatch, upgrade = UPGRADE, trust_remote_code = True, tokenizer_only_remote_code = True
    )
    import utils.transformers_version as tv

    base_config = {"model_type": "muse_glimmer"}
    monkeypatch.setattr(
        "utils.models.model_config.get_base_model_from_lora_identifier",
        lambda *a, **k: "unsloth/Muse-Glimmer-30B",
    )
    monkeypatch.setattr(
        tv,
        "_load_config_json",
        lambda target, *a, **kw: base_config if target == "unsloth/Muse-Glimmer-30B" else None,
    )
    assert _call(inf_mod, model = "someone/muse-glimmer-lora").custom_code_fallback is False


def test_unreadable_base_config_keeps_the_fallback_for_an_adapter(monkeypatch):
    inf_mod = _stub(
        monkeypatch, upgrade = UPGRADE, trust_remote_code = True, tokenizer_only_remote_code = True
    )
    import utils.transformers_version as tv

    monkeypatch.setattr(
        "utils.models.model_config.get_base_model_from_lora_identifier",
        lambda *a, **k: "unsloth/Muse-Glimmer-30B",
    )
    monkeypatch.setattr(
        tv,
        "_load_config_json",
        lambda target, *a, **kw: None
        if target == "unsloth/Muse-Glimmer-30B"
        else {"model_type": "muse_glimmer"},
    )
    assert _call(inf_mod, model = "someone/muse-glimmer-lora").custom_code_fallback is True


def test_unreadable_config_keeps_the_custom_code_fallback(monkeypatch):
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE, trust_remote_code = True)
    import utils.transformers_version as tv

    monkeypatch.setattr(tv, "_load_config_json", lambda *a, **kw: None)
    assert _call(inf_mod).custom_code_fallback is True


# LiquidAI/LFM3-Omni-2B config.json (the fields the router reads): custom code saved by 5.19.
LFM3_OMNI_CONFIG = {
    "model_type": "lfm3_omni",
    "transformers_version": "5.19.0.dev0",
    "auto_map": {
        "AutoConfig": "configuration_lfm3_omni.Lfm3OmniConfig",
        "AutoModel": "modeling_lfm3_omni.Lfm3OmniModel",
        "AutoModelForImageTextToText": "modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
    },
}
LFM3_UPGRADE = {
    "model_type": "lfm3_omni",
    "pypi_version": "5.22.2",
    "supported_in_pypi": True,
    "supported_in_main": True,
}


@pytest.mark.parametrize(
    ("latest_pin", "fallback"),
    [(None, False), ("5.17.0", False), ("5.18.0", True), ("5.22.2", True)],
)
def test_custom_code_known_to_break_on_its_tier_is_no_fallback(monkeypatch, latest_pin, fallback):
    inf_mod = _stub(monkeypatch, upgrade = LFM3_UPGRADE, trust_remote_code = True)
    import utils.transformers_version as tv

    monkeypatch.setattr(tv, "_load_config_json", lambda *a, **kw: LFM3_OMNI_CONFIG)
    monkeypatch.setattr(tv, "latest_venv_pinned_version", lambda: latest_pin)
    monkeypatch.setattr(tv, "_latest_tier_disabled", lambda: False)
    response = _call(inf_mod, model = "LiquidAI/LFM3-Omni-2B")
    assert response.requires_trust_remote_code is True
    assert response.custom_code_fallback is fallback
    if latest_pin:
        assert tv._route_remote_code("LiquidAI/LFM3-Omni-2B", LFM3_OMNI_CONFIG) == "latest"


def test_other_custom_code_newer_than_every_tier_keeps_the_fallback(monkeypatch):
    # The saving version is no minimum: UltraBERT-150M (saved by 5.16.1) loads on 5.15.1.
    inf_mod = _stub(monkeypatch, upgrade = LFM3_UPGRADE, trust_remote_code = True)
    import utils.transformers_version as tv

    config = {**LFM3_OMNI_CONFIG, "model_type": "ultrabert", "transformers_version": "5.16.1"}
    monkeypatch.setattr(tv, "_load_config_json", lambda *a, **kw: config)
    monkeypatch.setattr(tv, "latest_venv_pinned_version", lambda: None)
    assert _call(inf_mod, model = "dmis-lab/UltraBERT-150M").custom_code_fallback is True


def test_custom_code_an_installed_tier_covers_keeps_the_fallback(monkeypatch):
    inf_mod = _stub(monkeypatch, upgrade = LFM3_UPGRADE, trust_remote_code = True)
    import utils.transformers_version as tv

    config = {**LFM3_OMNI_CONFIG, "transformers_version": "5.15.0"}
    monkeypatch.setattr(tv, "_load_config_json", lambda *a, **kw: config)
    monkeypatch.setattr(tv, "latest_venv_pinned_version", lambda: None)
    assert _call(inf_mod, model = "LiquidAI/LFM3-Omni-2B").custom_code_fallback is True


def test_a_merely_offered_upgrade_keeps_4bit_when_custom_code_can_load_it(monkeypatch):
    # "Continue with custom code" installs nothing and loads bnb 4-bit; /validate exempts
    # these too.
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE, trust_remote_code = True)
    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is True
    assert response.forces_16bit is False


def test_an_active_sidecar_forces_16bit_even_with_custom_code(monkeypatch):
    # An active sidecar already routes the model and trains 16-bit, whatever the repo ships.
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE, trust_remote_code = True, latest_tier = True)
    assert _call(inf_mod).forces_16bit is True


def test_a_failing_preflight_never_fails_the_start(monkeypatch):
    # This gate is additive. If it raised, it would block starts that work today.
    inf_mod = _stub(monkeypatch)
    import utils.transformers_latest as latest_mod
    import utils.transformers_version as tv

    def _boom(*args, **kwargs):
        raise RuntimeError("network exploded")

    monkeypatch.setattr(latest_mod, "check_upgrade_for_model", _boom)
    monkeypatch.setattr(tv, "latest_tier_active_for", _boom)
    monkeypatch.setattr(inf_mod, "_requires_trust_remote_code_for_model", _boom)

    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is False
    assert response.forces_16bit is False


def _cached_snapshot(
    monkeypatch,
    root,
    repo_id = "org/model",
    commit = "commit-a",
):
    """A real HF-layout cache entry: the pin resolvers validate the layout AND the root."""
    from hub.utils import hf_cache_state

    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kwargs: [root])
    snapshot = root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / commit
    snapshot.mkdir(parents = True)
    (snapshot / "config.json").write_text("{}", encoding = "utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")
    return snapshot


def test_a_pinned_snapshot_is_what_gets_inspected(monkeypatch, tmp_path):
    # The worker loads the pinned snapshot, so inspect that, not the Hub's current config.
    inspected: list = []
    inf_mod = _stub(monkeypatch, upgrade = None, inspected = inspected)
    snapshot = _cached_snapshot(monkeypatch, tmp_path)

    response = _call(
        inf_mod,
        model = "org/model",
        model_snapshot_path = str(snapshot),
        model_snapshot_repo_id = "org/model",
        prefer_local_cache = True,
    )

    assert inspected, "the route must inspect something"
    assert all(target == str(snapshot) for target in inspected), inspected
    assert response.model_name == "org/model"


def test_a_selected_cache_directory_resolves_to_its_snapshot(monkeypatch, tmp_path):
    # With prefer_local_cache and no exact pin, a cache directory resolves to its snapshot.
    inspected: list = []
    inf_mod = _stub(monkeypatch, upgrade = None, inspected = inspected)
    snapshot = _cached_snapshot(monkeypatch, tmp_path)

    _call(
        inf_mod,
        model = "org/model",
        prefer_local_cache = True,
        model_local_path = str(snapshot.parent.parent),
    )

    assert all(target == str(snapshot) for target in inspected), inspected


def test_the_lora_base_is_resolved_from_the_pinned_snapshot(monkeypatch, tmp_path):
    # Resolve a LoRA's base from the load target, as the worker does, not the Hub's
    # current adapter_config.json.
    resolved_from: list = []
    inf_mod = _stub(monkeypatch, upgrade = None)
    snapshot = _cached_snapshot(monkeypatch, tmp_path)

    def _base(identifier, *args, **kwargs):
        resolved_from.append(identifier)
        return None

    monkeypatch.setattr("utils.models.model_config.get_base_model_from_lora_identifier", _base)

    _call(
        inf_mod,
        model = "org/model",
        model_snapshot_path = str(snapshot),
        model_snapshot_repo_id = "org/model",
        prefer_local_cache = True,
    )

    assert resolved_from == [str(snapshot)], resolved_from


def test_a_known_cached_model_with_no_path_still_resolves_its_snapshot(monkeypatch, tmp_path):
    # A cached row can carry a null cachePath; _resolve_model_snapshot searches every root.
    inspected: list = []
    inf_mod = _stub(monkeypatch, upgrade = None, inspected = inspected)
    snapshot = _cached_snapshot(monkeypatch, tmp_path)
    from hub.utils import hf_cache_state

    monkeypatch.setattr(
        hf_cache_state, "iter_repo_cache_dirs", lambda *a, **k: [snapshot.parent.parent]
    )

    _call(inf_mod, model = "org/model", prefer_local_cache = True)

    assert all(target == str(snapshot) for target in inspected), inspected


def test_an_unpinned_model_is_still_checked_by_identifier(monkeypatch):
    inspected: list = []
    inf_mod = _stub(monkeypatch, upgrade = None, inspected = inspected)
    _call(inf_mod)
    assert all(target == MODEL for target in inspected), inspected


def test_an_unresolvable_pin_falls_back_to_the_identifier(monkeypatch, tmp_path):
    # A gone snapshot 404s; the preflight is additive, so answer about the identifier.
    inspected: list = []
    inf_mod = _stub(monkeypatch, upgrade = None, inspected = inspected)

    _call(
        inf_mod,
        model = "org/model",
        prefer_local_cache = True,
        model_snapshot_path = str(tmp_path / "models--org--model" / "snapshots" / "gone"),
        model_snapshot_repo_id = "org/model",
    )

    assert all(target == "org/model" for target in inspected), inspected


def test_an_exact_4bit_resume_is_flagged_before_the_install_is_offered(monkeypatch):
    # A sidecar install on resume strands the checkpoint, so flag it before the dialog.
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE, trust_remote_code = True)
    monkeypatch.setattr(
        "storage.studio_db.get_run",
        lambda run_id: {"config_json": {"load_in_4bit": True}} if run_id == "run-42" else None,
    )
    monkeypatch.setattr(
        "core.training.provenance.exact_resume_resource_requirements",
        lambda config: (True, True),
    )

    assert _call(inf_mod, resume_run_id = "run-42").install_breaks_exact_resume is True
    assert _call(inf_mod).install_breaks_exact_resume is False
    assert _call(inf_mod, resume_run_id = "missing").install_breaks_exact_resume is False


def test_an_already_active_sidecar_is_not_blamed_on_the_install(monkeypatch):
    # The overlay is already installed, so the resume is refused (or 16-bit) whatever
    # this route answers; suppressing the dialog would change nothing for the better.
    inf_mod = _stub(monkeypatch, upgrade = UPGRADE, latest_tier = True)
    monkeypatch.setattr(
        "storage.studio_db.get_run", lambda run_id: {"config_json": {"load_in_4bit": True}}
    )
    monkeypatch.setattr(
        "core.training.provenance.exact_resume_resource_requirements",
        lambda config: (True, True),
    )

    assert _call(inf_mod, resume_run_id = "run-42").install_breaks_exact_resume is False


def test_route_is_off_the_openai_compatible_mount():
    # /v1 is the OpenAI-compatible surface; an Unsloth preflight has no business there.
    inf_mod = _route()
    paths = {route.path for route in inf_mod.studio_router.routes}
    assert "/transformers-upgrade-check" in paths
    assert "/transformers-upgrade-check" not in {route.path for route in inf_mod.router.routes}


def test_an_old_client_sends_the_identifier_alone():
    # Added fields must be optional for frontends built before them.
    from models.inference import TransformersUpgradeCheckRequest

    request = TransformersUpgradeCheckRequest(model_name = MODEL)
    assert request.prefer_local_cache is False
    assert (request.model_local_path, request.model_snapshot_path) == (None, None)
    assert (request.model_snapshot_repo_id, request.resume_run_id) == (None, None)


def test_a_minimal_response_reads_as_the_pre_gate_behaviour():
    from models.inference import TransformersUpgradeCheckResponse

    response = TransformersUpgradeCheckResponse(model_name = MODEL)
    assert response.requires_transformers_upgrade is False
    assert response.requires_trust_remote_code is False
    assert response.latest_tier_active is False
    assert response.forces_16bit is False
    assert response.install_breaks_exact_resume is False


@pytest.mark.parametrize(
    "latest_tier,installable,custom_code,expected",
    [
        (False, False, False, False),  # nothing to do at all
        (False, False, True, False),  # custom code only: loads today, in 4-bit
        (False, True, False, True),  # install-only upgrade: the install forces 16-bit
        (False, True, True, False),  # the fallback keeps 4-bit, so 16-bit is not claimed
        (True, False, False, True),  # already on the sidecar
        (True, False, True, True),
        (True, True, False, True),
        (True, True, True, True),
    ],
)
def test_forces_16bit_over_every_combination(
    monkeypatch, latest_tier, installable, custom_code, expected
):
    # The preview's VRAM figure reads this field, so every combination is tested exhaustively.
    upgrade = None
    if installable or custom_code:
        upgrade = {
            **UPGRADE,
            "supported_in_pypi": installable,
            "pypi_version": "5.15.0" if installable else None,
        }
    inf_mod = _stub(
        monkeypatch, upgrade = upgrade, latest_tier = latest_tier, trust_remote_code = custom_code
    )
    assert _call(inf_mod).forces_16bit is expected


@pytest.mark.parametrize(
    "failure",
    [
        OSError("network is unreachable"),
        TimeoutError("timed out"),
        ValueError("malformed config.json"),
        KeyError("architectures"),
    ],
)
def test_a_failing_preflight_never_escapes_the_route(monkeypatch, failure):
    # This route runs before every start, so it must never raise.
    inf_mod = _route()
    import utils.transformers_latest as latest_mod
    import utils.transformers_version as tv

    def _boom(*args, **kwargs):
        raise failure

    monkeypatch.setattr(inf_mod, "_requires_trust_remote_code_for_model", _boom)
    monkeypatch.setattr(
        inf_mod, "_hf_offline_if_unreachable", lambda: __import__("contextlib").nullcontext()
    )
    monkeypatch.setattr(latest_mod, "check_upgrade_for_model", _boom)
    monkeypatch.setattr(tv, "latest_tier_active_for", _boom)
    monkeypatch.setattr(
        "utils.models.model_config.get_base_model_from_lora_identifier", lambda *a, **k: None
    )

    response = _call(inf_mod)
    assert response.requires_transformers_upgrade is False
    assert response.forces_16bit is False


def test_the_route_is_behind_authentication():
    # Otherwise this is a new way to make the server fetch an arbitrary repo id.
    import inspect

    inf_mod = _route()
    subject = inspect.signature(inf_mod.check_transformers_upgrade_route).parameters[
        "current_subject"
    ]
    assert subject.default is not inspect.Parameter.empty


def _validate_body():
    src = (Path(_BACKEND_DIR) / "routes" / "inference.py").read_text(encoding = "utf-8")
    return src.split("async def validate_model", 1)[1].split("\nasync def ", 1)[0]


def test_chat_validate_narrows_the_fallback_before_its_16bit_flip():
    body = _validate_body()
    call = body.index("_custom_code_can_stand_in(")
    assert "security_targets" in body[call : call + 200]
    assert body.index("_requires_trust_remote_code_for_model(_t") < call
    assert call < body.index("Mirror /load's latest-sidecar 16-bit flip")
    assert "custom_code_fallback = await _custom_code_can_stand_in(" in body
    assert "requires_trust_remote_code = await _custom_code_can_stand_in(" not in body
    flip = body.split("Mirror /load's latest-sidecar 16-bit flip", 1)[1]
    assert "not custom_code_fallback" in flip.split("_guard_chat_load_against_training", 1)[0]
    assert "requires_trust_remote_code = requires_trust_remote_code," in body
    assert "custom_code_fallback = custom_code_fallback" in body


def _stand_in(
    monkeypatch,
    configs,
    requires = True,
    upgrade = UPGRADE,
    targets = (MODEL,),
):
    inf_mod = _route()
    import utils.transformers_version as tv

    monkeypatch.setattr(
        inf_mod, "_hf_offline_if_unreachable", lambda: __import__("contextlib").nullcontext()
    )
    monkeypatch.setattr(tv, "_load_config_json", lambda target, *a, **kw: configs.get(target))
    from models.inference import TransformersUpgradeInfo

    info = TransformersUpgradeInfo(**upgrade) if upgrade else None
    return asyncio.run(inf_mod._custom_code_can_stand_in(requires, info, list(targets), None))


def test_chat_validate_tokenizer_only_auto_map_is_no_fallback(monkeypatch):
    assert _stand_in(monkeypatch, {MODEL: {"model_type": "muse_glimmer"}}) is False


def test_chat_validate_keeps_a_real_custom_config(monkeypatch):
    config = {"model_type": "muse_glimmer", "auto_map": {"AutoConfig": "configuration_muse.C"}}
    assert _stand_in(monkeypatch, {MODEL: config}) is True
    assert _stand_in(monkeypatch, {MODEL: {"model_type": "x"}}, upgrade = None) is True
    assert _stand_in(monkeypatch, {MODEL: {"model_type": "x"}}, requires = False) is False
