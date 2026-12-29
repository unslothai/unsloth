# SPDX-License-Identifier: AGPL-3.0-only
"""Native browser qualification: informational until managed authority exists."""

import asyncio
from types import SimpleNamespace
import pytest

from hub.schemas.inventory import GgufVariantDetail, GgufVariantsResponse
from hub.services.models import gguf_variants

REPO = "prism-ml/Ternary-Bonsai-2-2B-gguf"
PQ = "Ternary-Bonsai-2-2B-PQ2_0.gguf"
Q2 = "Ternary-Bonsai-2-2B-Q2_0.gguf"


def test_browser_known_prism_pack_is_downloadable_but_not_stock_recommended(monkeypatch):
    response = GgufVariantsResponse(
        repo_id = REPO,
        variants = [
            GgufVariantDetail(filename = PQ, quant = "PQ2_0", size_bytes = 517312992),
            GgufVariantDetail(filename = Q2, quant = "Q2_0", size_bytes = 546689504),
        ],
        default_variant = "PQ2_0",
    )

    async def answer(*args, **kwargs):
        return SimpleNamespace(response = response)

    monkeypatch.setattr(gguf_variants, "get_gguf_variants_answer", answer)
    result = asyncio.run(gguf_variants.get_gguf_variants_response(REPO))
    assert result.default_variant == "Q2_0"
    assert result.variants[0].runtime_requirement.distribution_id == "prismml"
    assert result.variants[0].runtime_requirement.status == "requires_qualified_runtime"
    assert result.variants[0].runtime_requirement.release_tag == "prism-b12220-41c86f7"
    assert result.variants[0].runtime_requirement.qualified_runtime_ids == []
    assert result.variants[1].runtime_requirement is None
    # Do not mutate cached source answers; compatibility is projected per request.
    assert response.default_variant == "PQ2_0"


@pytest.mark.parametrize(
    "repo,filename,quant",
    [
        ("other/Ternary-Bonsai-2-2B-gguf", PQ, "PQ2_0"),
        (REPO, "Ternary-Bonsai-2-2B-PTQ1_0.gguf", "PTQ1_0"),
        (REPO, "Ternary-Bonsai-2-2B-Q2_0_g64.gguf", "Q2_0_g64"),
        (REPO, "subfolder/" + PQ, "PQ2_0"),
        (REPO, PQ, "Q2_0"),
    ],
)
def test_no_unmeasured_variant_inherits_prism_pack_claim(monkeypatch, repo, filename, quant):
    row = GgufVariantDetail(filename = filename, quant = quant, size_bytes = 517312992)
    response = GgufVariantsResponse(repo_id = repo, variants = [row], default_variant = quant)

    async def answer(*args, **kwargs):
        return SimpleNamespace(response = response)

    monkeypatch.setattr(gguf_variants, "get_gguf_variants_answer", answer)
    result = asyncio.run(gguf_variants.get_gguf_variants_response(repo))
    assert result.variants[0].runtime_requirement is None
    assert result.default_variant == quant


def test_exact_packed_download_prefers_verified_projector_without_changing_stock():
    from hub.utils.gguf_plan import build_gguf_variant_plans

    def sibling(name, size, sha):
        return SimpleNamespace(rfilename = name, size = size, lfs = {"sha256": sha})

    packed = sibling(
        PQ, 517312992, "d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928"
    )
    stock = sibling(Q2, 546689504, "c" * 64)
    q8 = sibling(
        "Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf",
        364664352,
        "ac9934e8d7966d0d62442c202ec8fdad99a045dea79366c1a4a246a46f5c0533",
    )
    bf16 = sibling("Ternary-Bonsai-2-2B-mmproj-BF16.gguf", 800000000, "b" * 64)
    plans = build_gguf_variant_plans([packed, stock, bf16, q8], REPO)
    assert plans["pq2_0"].target_filenames == (PQ, q8.rfilename)
    assert plans["pq2_0"].mmproj_filenames == frozenset({q8.rfilename})
    assert plans["q2_0"].target_filenames == (Q2, bf16.rfilename)
    assert build_gguf_variant_plans([packed, stock, bf16, q8], "other/Bonsai")[
        "pq2_0"
    ].target_filenames == (PQ, bf16.rfilename)
    packed.lfs = {"sha256": "a" * 64}
    assert build_gguf_variant_plans([packed, stock, bf16, q8], REPO)["pq2_0"].target_filenames == (
        PQ,
        bf16.rfilename,
    )


def test_browser_reports_installed_exact_named_profile_only_in_launch_qualification(monkeypatch):
    from utils.prebuilt import prismml_managed_isolated as managed

    response = GgufVariantsResponse(
        repo_id = REPO,
        variants = [
            GgufVariantDetail(filename = PQ, quant = "PQ2_0", size_bytes = 517312992, downloaded = True),
            GgufVariantDetail(filename = Q2, quant = "Q2_0", size_bytes = 546689504),
        ],
        default_variant = "PQ2_0",
    )

    async def answer(*args, **kwargs):
        return SimpleNamespace(response = response)

    monkeypatch.setattr(gguf_variants, "get_gguf_variants_answer", answer)
    monkeypatch.setattr(managed, "launch_active", lambda: True)
    monkeypatch.setattr(managed, "qualified_cached_profile_ids", lambda: ["verified-probe-profile"])
    result = asyncio.run(gguf_variants.get_gguf_variants_response(REPO))
    assert result.variants[0].runtime_requirement.status == "qualified_runtime_registered"
    assert result.variants[0].runtime_requirement.qualified_runtime_ids == [
        "verified-probe-profile"
    ]
    # Installed is not the model's current runtime selection; stock default remains safe.
    assert result.default_variant == "Q2_0"


def test_production_browser_uses_exact_cache_qualified_profile_ids(monkeypatch):
    from routes import llama_runtime_profiles as runtime_routes
    from utils.prebuilt import runtime_qualification as managed

    response = GgufVariantsResponse(
        repo_id = REPO,
        variants = [
            GgufVariantDetail(
                filename = PQ,
                quant = "PQ2_0",
                size_bytes = 517312992,
                downloaded = True,
                cache_path = "verified-cache",
            ),
            GgufVariantDetail(filename = Q2, quant = "Q2_0", size_bytes = 546689504),
        ],
        default_variant = "PQ2_0",
    )

    async def answer(*args, **kwargs):
        return SimpleNamespace(response = response)

    monkeypatch.setattr(gguf_variants, "get_gguf_variants_answer", answer)
    monkeypatch.setattr(runtime_routes, "named_launch_ready", lambda: True)
    checked = []
    monkeypatch.setattr(
        managed,
        "qualified_cached_profile_ids",
        lambda *args: checked.append(args) or ["vulkan-profile", "hip-profile"],
    )
    result = asyncio.run(gguf_variants.get_gguf_variants_response(REPO))
    assert checked == [(REPO, PQ, 517312992, "verified-cache")]
    assert result.variants[0].runtime_requirement.qualified_runtime_ids == [
        "vulkan-profile",
        "hip-profile",
    ]
    assert result.default_variant == "Q2_0"


def test_no_downloaded_prismml_candidate_does_not_submit_hash_work(monkeypatch):
    from hub.services.models import prismml_browser as browser

    row = GgufVariantDetail(filename = PQ, quant = "PQ2_0", size_bytes = 517312992, downloaded = False)
    response = GgufVariantsResponse(repo_id = REPO, variants = [row], default_variant = "PQ2_0")
    monkeypatch.setattr(
        browser._QUALIFICATION_POOL,
        "submit",
        lambda *a, **k: pytest.fail("unmeasured row submitted hash work"),
    )
    result = asyncio.run(browser.annotate_prismml_browser_response_async(REPO, response))
    assert result.variants[0].runtime_requirement.qualified_runtime_ids == []
    row.downloaded = True
    assert (
        asyncio.run(browser.annotate_prismml_browser_response_async("another/repo", response))
        is response
    )


def test_qualification_submission_failure_releases_slot(monkeypatch):
    from hub.services.models import prismml_browser as browser

    response = GgufVariantsResponse(
        repo_id = REPO,
        variants = [
            GgufVariantDetail(filename = PQ, quant = "PQ2_0", size_bytes = 517312992, downloaded = True)
        ],
    )

    def reject(*args, **kwargs):
        raise RuntimeError("test executor refused work")

    monkeypatch.setattr(browser._QUALIFICATION_POOL, "submit", reject)
    with pytest.raises(RuntimeError, match = "test executor refused"):
        asyncio.run(browser.annotate_prismml_browser_response_async(REPO, response))
    assert browser._QUALIFICATION_SLOT.acquire(blocking = False)
    browser._QUALIFICATION_SLOT.release()


def test_qualified_projector_does_not_adopt_unrelated_nested_model_projector():
    from hub.utils.gguf_plan import build_gguf_variant_plans

    def sibling(name, size, sha):
        return SimpleNamespace(rfilename = name, size = size, lfs = {"sha256": sha})

    packed = sibling(
        PQ, 517312992, "d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928"
    )
    q8 = sibling(
        "Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf",
        364664352,
        "ac9934e8d7966d0d62442c202ec8fdad99a045dea79366c1a4a246a46f5c0533",
    )
    other = sibling("another-model/other-Q4_K_M.gguf", 900000000, "d" * 64)
    other_proj = sibling("another-model/mmproj-BF16.gguf", 800000000, "e" * 64)
    plans = build_gguf_variant_plans([packed, q8, other, other_proj], REPO)
    assert plans["pq2_0"].target_filenames == (PQ, q8.rfilename)
    assert other_proj.rfilename not in plans["pq2_0"].mmproj_filenames
    ordinary = next(plan for plan in plans.values() if other.rfilename in plan.main_filenames)
    # Root projectors may be shared under upstream's folder policy. Named
    # qualification must not change the ordinary variant's companion choice.
    ordinary_reference = next(
        plan
        for plan in build_gguf_variant_plans(
            [packed, q8, other, other_proj], "other/Bonsai"
        ).values()
        if other.rfilename in plan.main_filenames
    )
    assert other_proj.rfilename in ordinary.mmproj_filenames
    assert ordinary.target_filenames == ordinary_reference.target_filenames
    assert ordinary.mmproj_filenames == ordinary_reference.mmproj_filenames
