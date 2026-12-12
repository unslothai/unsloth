# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, StrictStr
from starlette.concurrency import run_in_threadpool

from auth.authentication import get_current_subject
from utils.account_context import current_account_id
from core.training.rewards import (
    MAX_REWARD_MD_BYTES,
    MAX_REWARD_ZIP_BYTES,
    RewardError,
    RewardExistsError,
    RewardNotFoundError,
    delete_reward,
    export_reward,
    get_reward,
    import_reward,
    import_reward_zip,
    list_rewards,
    normalize_reward_name,
    parse_reward_markdown,
    preview_scores,
)


router = APIRouter()


class RewardRecord(BaseModel):
    name: str
    kind: Literal["rule", "python"] = "rule"
    description: str = ""
    source: Literal["user", "bundled"]
    valid: bool
    shadowed: bool = False
    error: Optional[str] = None
    rule: Optional[dict[str, Any]] = None
    entry: Optional[str] = None
    code: Optional[str] = None


class RewardImportRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    markdown: StrictStr = Field(..., max_length = MAX_REWARD_MD_BYTES)
    overwrite: StrictBool = False


class RewardExport(BaseModel):
    name: str
    markdown: str


class RewardPreviewItem(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: Optional[StrictStr] = None
    markdown: Optional[StrictStr] = Field(None, max_length = MAX_REWARD_MD_BYTES)
    weight: float = Field(1.0, ge = -10, le = 10, allow_inf_nan = False)


class RewardPreviewRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    rewards: list[RewardPreviewItem] = Field(..., min_length = 1, max_length = 16)
    completion: StrictStr = Field(..., max_length = 64 * 1024)
    # One raw dataset row and the run's role mapping: the backend builds the reward inputs the
    # way training does. With no row, a sample answer stands in.
    row: Optional[dict[StrictStr, JsonValue]] = Field(None, max_length = 1024)
    mapping: Optional[dict[StrictStr, StrictStr]] = Field(None, max_length = 1024)
    # Try it's edited answer, in place of the row's answer cell.
    reference: Optional[StrictStr] = Field(None, max_length = 16 * 1024)
    system_prompt: Optional[StrictStr] = Field(None, max_length = 16 * 1024)
    explain: StrictBool = False
    # Same choice as a run's grpo_python_reward_isolation: no OS sandbox, no Python preview.
    python_reward_isolation: Literal["required", "auto"] = "required"


class RewardPreviewScore(BaseModel):
    name: str
    score: Optional[float]
    weighted: Optional[float]
    explanation: Optional[dict[str, Any]] = None
    # Set when this reward could not score; the others still did.
    error: Optional[str] = None


class RewardPreviewIsolation(BaseModel):
    backend: str
    os_isolation: bool


class RewardPreviewResponse(BaseModel):
    scores: list[RewardPreviewScore]
    total: float
    isolation: Optional[RewardPreviewIsolation] = None


def _http_error(exc: RewardError) -> HTTPException:
    if isinstance(exc, RewardNotFoundError):
        return HTTPException(status_code = 404, detail = str(exc))
    if isinstance(exc, RewardExistsError):
        return HTTPException(status_code = 409, detail = str(exc))
    return HTTPException(status_code = 400, detail = str(exc))


@router.get("", response_model = list[RewardRecord])
def get_rewards(current_subject: str = Depends(get_current_subject)) -> list[dict[str, Any]]:
    try:
        return list_rewards()
    except OSError as exc:
        raise HTTPException(status_code = 500, detail = "Could not read the reward library.") from exc


@router.post("", response_model = RewardRecord, status_code = 201)
def import_reward_route(
    payload: RewardImportRequest, current_subject: str = Depends(get_current_subject)
) -> dict[str, Any]:
    try:
        return import_reward(payload.markdown, overwrite = payload.overwrite)
    except RewardError as exc:
        raise _http_error(exc) from exc


@router.post("/import-zip", response_model = list[RewardRecord], status_code = 201)
async def import_reward_zip_route(
    request: Request,
    overwrite: bool = Query(False),
    current_subject: str = Depends(get_current_subject),
) -> list[dict[str, Any]]:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_REWARD_ZIP_BYTES:
            raise HTTPException(status_code = 413, detail = "The ZIP is too large.")
    try:
        return await run_in_threadpool(import_reward_zip, bytes(data), overwrite = overwrite)
    except RewardError as exc:
        raise _http_error(exc) from exc


# Unset explanations are left out, so callers that do not ask keep the old response shape.
@router.post("/preview", response_model = RewardPreviewResponse, response_model_exclude_unset = True)
def preview_rewards(
    payload: RewardPreviewRequest, current_subject: str = Depends(get_current_subject)
) -> dict[str, Any]:
    try:
        specs = []
        for item in payload.rewards:
            if item.markdown is not None:
                specs.append(parse_reward_markdown(item.markdown))
            elif item.name:
                specs.append(get_reward(item.name))
            else:
                raise RewardError("Each preview item needs a name or markdown.")
        results, isolation = preview_scores(
            specs,
            payload.completion,
            payload.row,
            payload.mapping,
            payload.reference,
            payload.system_prompt,
            explain = payload.explain,
            owner = current_account_id(),
            python_isolation = payload.python_reward_isolation,
        )
    except RewardError as exc:
        raise _http_error(exc) from exc
    scores = [
        {**r, "weighted": None if r["score"] is None else r["score"] * item.weight}
        for r, item in zip(results, payload.rewards)
    ]
    return {
        "scores": scores,
        "total": sum(s["weighted"] for s in scores if s["weighted"] is not None),
        "isolation": isolation,
    }


class PythonIsolationStatus(BaseModel):
    # What Start would be refused with under this isolation setting; None when it can run.
    refusal: Optional[str] = None


@router.get("/python-isolation", response_model = PythonIsolationStatus)
def python_isolation_status(
    mode: Literal["required", "auto"] = "required",
    current_subject: str = Depends(get_current_subject),
) -> dict[str, Any]:
    from core.training.python_rewards import python_isolation_refusal
    return {"refusal": python_isolation_refusal(mode)}


@router.get("/{name}/export", response_model = RewardExport)
def export_reward_route(
    name: str, current_subject: str = Depends(get_current_subject)
) -> dict[str, Any]:
    try:
        return {"name": normalize_reward_name(name), "markdown": export_reward(name)}
    except RewardError as exc:
        raise _http_error(exc) from exc


@router.delete("/{name}", status_code = 204, response_class = Response)
def delete_reward_route(name: str, current_subject: str = Depends(get_current_subject)) -> Response:
    try:
        delete_reward(name)
    except RewardError as exc:
        raise _http_error(exc) from exc
    return Response(status_code = 204)
