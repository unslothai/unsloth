# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import ConfigDict, Field, FiniteFloat, model_validator

from auth.authentication import get_current_subject
from storage.sidebar_sections import get_sidebar_layout, save_sidebar_layout
from utils.lazy_model import BaseModel
from utils.valid_unicode import valid_unicode

router = APIRouter(dependencies = [Depends(get_current_subject)])
SectionId = Annotated[str, Field(min_length = 1, max_length = 1024)]
# Existing chat and project IDs can be longer than section IDs.
RowId = Annotated[str, Field(min_length = 1)]


class Section(BaseModel):
    name: Annotated[str, Field(min_length = 1, max_length = 60)]
    sort: Literal["manual", "updated"]
    createdAt: Optional[FiniteFloat] = None
    modifiedAt: Optional[FiniteFloat] = None


class Layout(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    sections: dict[SectionId, Section] = Field(default_factory = dict)
    sectionByChatId: dict[RowId, SectionId] = Field(default_factory = dict)
    sectionByProjectId: dict[RowId, SectionId] = Field(default_factory = dict)
    sectionByPageId: dict[RowId, SectionId] = Field(default_factory = dict)
    # Merged edits can make a saved order longer than either snapshot.
    rowOrder: dict[SectionId, list[RowId]] = Field(default_factory = dict)
    sectionOrder: list[SectionId] = Field(default_factory = list)


class OrderMove(BaseModel):
    sectionId: Optional[SectionId]
    id: RowId
    targetId: Optional[RowId]
    edge: Literal["top", "bottom"]
    afterUnpin: bool = False
    unpinKind: Optional[Literal["chat", "project"]] = None


class LayoutEdit(BaseModel):
    operationId: Annotated[str, Field(min_length = 1, max_length = 128)]
    # No base: the browser is importing its legacy data.
    base: Optional[Layout]
    layout: Layout
    orderMoves: list[OrderMove] = Field(default_factory = list)

    # The page cuts long names, perhaps inside an emoji.
    _valid_unicode = model_validator(mode = "before")(valid_unicode)


@router.get("/sidebar-sections", response_model = Layout, response_model_exclude_none = True)
def get_sidebar_sections():
    return get_sidebar_layout()


@router.post("/sidebar-sections", response_model = Layout, response_model_exclude_none = True)
def sync_sidebar_sections(edit: LayoutEdit):
    return save_sidebar_layout(
        edit.operationId,
        (edit.base or Layout()).model_dump(exclude_none = True),
        edit.layout.model_dump(exclude_none = True),
        importing = edit.base is None,
        order_moves = [move.model_dump() for move in edit.orderMoves],
    )
