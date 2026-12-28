# SPDX-License-Identifier: AGPL-3.0-only
"""Informational compatibility for the exact tested packed Bonsai2 2B model.

A listing file name and size are not a hash or approval. Show registered
compatibility only for exact completed cache files and a currently catalog-
bound profile, without choosing it automatically or granting execution authority. No other
repo, graph, variant, or local file inherits this narrow candidate notice.
"""

from typing import Optional
from hub.schemas.inventory import GgufRuntimeRequirement, GgufVariantsResponse

from hub.utils.prismml_qualification import (
    REPO as _REPO, PACKED as _PACKED, STOCK as _STOCK,
    PACKED_SIZE, STOCK_SIZE,
)


def annotate_prismml_browser_response(repo_id: str, response: GgufVariantsResponse, *, local_path: Optional[str] = None):
    if local_path is not None or repo_id.casefold() != _REPO.casefold() or response.repo_id.casefold() != _REPO.casefold():
        return response
    packed_rows = [row for row in response.variants if row.filename == _PACKED
                   and row.quant.casefold() == "pq2_0" and row.size_bytes == PACKED_SIZE]
    if not packed_rows:
        return response
    # Responses can originate from a shared cache; do not mutate the cached body.
    projected = response.model_copy(deep = True)
    for row in projected.variants:
        if row.filename == _PACKED and row.quant.casefold() == "pq2_0" and row.size_bytes == PACKED_SIZE:
            from utils.prebuilt import prismml_managed_isolated as managed_test
            from routes import llama_runtime_profiles as runtime_routes
            from utils.prebuilt import runtime_qualification as qualification
            ids=[]
            if row.downloaded and runtime_routes.named_launch_ready():
                ids=qualification.qualified_cached_profile_ids(repo_id,row.filename,row.size_bytes,row.cache_path)
            elif row.downloaded and managed_test.launch_active():
                ids=managed_test.qualified_cached_profile_ids()
            row.runtime_requirement = GgufRuntimeRequirement(
                distribution_id = "prismml", release_tag = "prism-b12220-41c86f7",
                status = "qualified_runtime_registered" if ids else "requires_qualified_runtime",
                qualified_runtime_ids = ids,
            )
    if projected.default_variant and projected.default_variant.casefold() == "pq2_0":
        projected.default_variant = next((row.quant for row in projected.variants
            if row.filename == _STOCK and row.quant.casefold() == "q2_0" and row.size_bytes == STOCK_SIZE), None)
    return projected
