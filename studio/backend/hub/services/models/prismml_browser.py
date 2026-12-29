# SPDX-License-Identifier: AGPL-3.0-only
"""Informational compatibility for the exact tested packed Bonsai2 2B model.

A listing file name and size are not a hash or approval. Show registered
compatibility only for exact completed cache files and a currently catalog-
bound profile, without choosing it automatically or granting execution authority. No other
repo, graph, variant, or local file inherits this narrow candidate notice.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextvars
import threading
from typing import Optional
from hub.schemas.inventory import GgufRuntimeRequirement, GgufVariantsResponse

from hub.utils.prismml_qualification import (
    REPO as _REPO,
    PACKED as _PACKED,
    STOCK as _STOCK,
    PACKED_SIZE,
    STOCK_SIZE,
)


# Unlike ordinary metadata listings, compatibility can read the entire model
# and projector. One process-wide slot, shared by both pickers, avoids piling
# those reads into the hub, disk or default executor. A cancelled caller
# cannot release the slot while its underlying worker still runs.
_QUALIFICATION_POOL = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "prismml-qualification")
_QUALIFICATION_SLOT = threading.Lock()


def _packed_listing(repo_id, response, local_path):
    return (
        local_path is None
        and repo_id.casefold() == _REPO.casefold()
        and response.repo_id.casefold() == _REPO.casefold()
    )


def _packed_row(row):
    return (
        row.filename == _PACKED
        and row.quant.casefold() == "pq2_0"
        and row.size_bytes == PACKED_SIZE
    )


def annotate_prismml_browser_response(
    repo_id: str,
    response: GgufVariantsResponse,
    *,
    local_path: Optional[str] = None,
):
    if not _packed_listing(repo_id, response, local_path) or not any(
        _packed_row(row) for row in response.variants
    ):
        return response
    # Responses can originate from a shared cache; do not mutate the cached body.
    projected = response.model_copy(deep = True)
    for row in projected.variants:
        if _packed_row(row):
            from utils.prebuilt import prismml_managed_isolated as managed_test
            from routes import llama_runtime_profiles as runtime_routes
            from utils.prebuilt import runtime_qualification as qualification

            ids = []
            if row.downloaded and runtime_routes.named_launch_ready():
                ids = qualification.qualified_cached_profile_ids(
                    repo_id, row.filename, row.size_bytes, row.cache_path
                )
            elif row.downloaded and managed_test.launch_active():
                ids = managed_test.qualified_cached_profile_ids()
            row.runtime_requirement = GgufRuntimeRequirement(
                distribution_id = "prismml",
                release_tag = "prism-b12220-41c86f7",
                status = "qualified_runtime_registered" if ids else "requires_qualified_runtime",
                qualified_runtime_ids = ids,
            )
    if projected.default_variant and projected.default_variant.casefold() == "pq2_0":
        projected.default_variant = next(
            (
                row.quant
                for row in projected.variants
                if row.filename == _STOCK
                and row.quant.casefold() == "q2_0"
                and row.size_bytes == STOCK_SIZE
            ),
            None,
        )
    return projected


async def annotate_prismml_browser_response_async(
    repo_id: str,
    response: GgufVariantsResponse,
    *,
    local_path: Optional[str] = None,
):
    # Unmatched or not-downloaded rows cannot reach the byte-verification
    # branch. Read readiness only inside annotation, never cache or infer it.
    if not _packed_listing(repo_id, response, local_path) or not any(
        row.downloaded and _packed_row(row) for row in response.variants
    ):
        return annotate_prismml_browser_response(repo_id, response, local_path = local_path)

    # Wait cooperatively before submitting, not inside an executor thread.
    # A global threading lock also bounds concurrent calls from separate loops.
    while not _QUALIFICATION_SLOT.acquire(blocking = False):
        await asyncio.sleep(0.05)
    try:
        future = _QUALIFICATION_POOL.submit(
            contextvars.copy_context().run,
            annotate_prismml_browser_response,
            repo_id,
            response,
            local_path = local_path,
        )
    except BaseException:
        _QUALIFICATION_SLOT.release()
        raise
    # The concurrent future (not the awaiting asyncio Task) owns the slot.
    # Its callback runs even if cancellation prevents the worker from starting.
    future.add_done_callback(lambda _: _QUALIFICATION_SLOT.release())
    return await asyncio.wrap_future(future)
