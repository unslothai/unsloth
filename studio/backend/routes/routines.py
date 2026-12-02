# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from auth.authentication import authenticated_via_api_key, get_current_subject
from models.data_recipe import RecipePayload
from routes.provider_credentials import require_ui_session
from storage import routines_db as db


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    require_ui_session(via_api_key)


router = APIRouter(dependencies = [Depends(get_current_subject), Depends(_require_ui_session)])


class RoutineStep(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    kind: Literal["recipe", "folder_sync"]
    recipe: RecipePayload | None = None
    folder_id: str | None = Field(default = None, min_length = 1, max_length = 200)
    label: str = Field(min_length = 1, max_length = 120)

    @model_validator(mode = "after")
    def valid_input(self):
        if self.kind == "recipe" and (self.recipe is None or not self.recipe.recipe.get("columns")):
            raise ValueError("A recipe step needs a configured Data Recipe")
        if self.kind == "folder_sync" and not self.folder_id:
            raise ValueError("A folder sync step needs a linked folder")
        if (self.kind == "recipe" and self.folder_id) or (
            self.kind == "folder_sync" and self.recipe
        ):
            raise ValueError("Step input does not match its kind")
        return self


class RoutineInput(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    name: str = Field(min_length = 1, max_length = 120)
    steps: list[RoutineStep] = Field(min_length = 1, max_length = 10)
    interval_minutes: int = Field(ge = 1, le = 10080)
    enabled: bool = True


class EnabledInput(BaseModel):
    enabled: bool


def _validate_steps(payload: RoutineInput) -> None:
    if not payload.name.strip():
        raise HTTPException(status_code = 422, detail = "Routine name cannot be blank")
    for step in payload.steps:
        if step.kind == "folder_sync":
            from core.rag.folder_sync import get_folder
            from routes.rag import _rag_unavailable_as_503, _require_rag

            _require_rag()
            with _rag_unavailable_as_503():
                folder = get_folder(step.folder_id)
            if (
                not folder
                or folder["status"] == "retired"
                or folder["delete_remove_index"] is not None
            ):
                raise HTTPException(status_code = 404, detail = "Linked folder not found")


@router.get("")
def list_routines():
    return {"routines": db.list_routines()}


@router.post("")
def create_routine(payload: RoutineInput):
    _validate_steps(payload)
    return db.save_routine(
        routine_id = None,
        name = payload.name.strip(),
        steps = [step.model_dump(exclude_none = True) for step in payload.steps],
        interval_minutes = payload.interval_minutes,
        enabled = payload.enabled,
    )


@router.put("/{routine_id}")
def update_routine(routine_id: str, payload: RoutineInput):
    _validate_steps(payload)
    try:
        return db.save_routine(
            routine_id = routine_id,
            name = payload.name.strip(),
            steps = [step.model_dump(exclude_none = True) for step in payload.steps],
            interval_minutes = payload.interval_minutes,
            enabled = payload.enabled,
        )
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Routine not found") from exc


@router.patch("/{routine_id}/enabled")
def change_enabled(routine_id: str, payload: EnabledInput):
    routine = db.set_enabled(routine_id, payload.enabled)
    if routine is None:
        raise HTTPException(status_code = 404, detail = "Routine not found")
    return routine


@router.post("/{routine_id}/run")
def run_routine(routine_id: str):
    try:
        return {"run_id": db.run_now(routine_id)}
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Routine not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.get("/{routine_id}/runs")
def list_routine_runs(routine_id: str):
    if db.get_routine(routine_id) is None:
        raise HTTPException(status_code = 404, detail = "Routine not found")
    return {"runs": db.list_runs(routine_id)}
