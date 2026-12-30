# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prompt storage API routes backed by studio.db."""

from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import Field

from auth.authentication import get_current_subject
from storage.studio_db import (
    bulk_upsert_prompt_entries,
    bulk_upsert_prompt_lists,
    delete_prompt_entry,
    delete_prompt_list_db,
    list_prompt_entries,
    list_prompt_lists_db,
    upsert_prompt_entry,
    upsert_prompt_list,
)
from utils.lazy_model import BaseModel

router = APIRouter()

# sqlite INTEGER is signed 64-bit: a wider value raises OverflowError (a 500) where it is bound.
SqliteInt = Annotated[int, Field(ge = -(2**63), le = 2**63 - 1)]


class PromptEntry(BaseModel):
    id: str = Field(max_length = 128)
    name: str = Field(max_length = 500)
    text: str = Field(max_length = 100_000)
    createdAt: SqliteInt
    updatedAt: SqliteInt
    kind: Optional[Literal["image", "video", "audio", "music"]] = None
    itemId: Optional[str] = Field(default = None, max_length = 512)


class PromptList(BaseModel):
    id: str = Field(max_length = 128)
    name: str = Field(max_length = 500)
    items: list[str] = Field(max_length = 10_000)
    createdAt: SqliteInt
    updatedAt: SqliteInt


class BulkEntriesRequest(BaseModel):
    entries: list[PromptEntry]


class BulkListsRequest(BaseModel):
    lists: list[PromptList]


def _listed_entry(entry: dict) -> dict:
    from core.library import prompt_key

    return {**entry, **prompt_key(" ".join(entry["text"].split()))}


@router.get("/entries")
def get_entries(current_subject: str = Depends(get_current_subject)):
    return {"entries": [_listed_entry(entry) for entry in list_prompt_entries()]}


@router.put("/entries/{entry_id}")
def put_entry(
    entry_id: str,
    entry: PromptEntry,
    current_subject: str = Depends(get_current_subject),
):
    if entry.id != entry_id:
        raise HTTPException(status_code = 400, detail = "ID mismatch")
    return _listed_entry(upsert_prompt_entry(entry.model_dump()))


@router.delete("/entries/{entry_id}", status_code = 204)
def remove_entry(entry_id: str, current_subject: str = Depends(get_current_subject)):
    delete_prompt_entry(entry_id)


@router.post("/entries/bulk")
def bulk_entries(req: BulkEntriesRequest, current_subject: str = Depends(get_current_subject)):
    count = bulk_upsert_prompt_entries([e.model_dump() for e in req.entries])
    return {"count": count}


@router.get("/lists")
def get_lists(current_subject: str = Depends(get_current_subject)):
    return {"lists": list_prompt_lists_db()}


@router.put("/lists/{list_id}")
def put_list(
    list_id: str,
    lst: PromptList,
    current_subject: str = Depends(get_current_subject),
):
    if lst.id != list_id:
        raise HTTPException(status_code = 400, detail = "ID mismatch")
    return upsert_prompt_list(lst.model_dump())


@router.delete("/lists/{list_id}", status_code = 204)
def remove_list(list_id: str, current_subject: str = Depends(get_current_subject)):
    delete_prompt_list_db(list_id)


@router.post("/lists/bulk")
def bulk_lists(req: BulkListsRequest, current_subject: str = Depends(get_current_subject)):
    count = bulk_upsert_prompt_lists([l.model_dump() for l in req.lists])
    return {"count": count}
