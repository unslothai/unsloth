# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator
from auth.authentication import get_current_subject
from core.inference import user_questions

router = APIRouter()


class Answer(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    thread_id: str = Field(min_length = 1, max_length = 256)
    answer: str = Field(default = "", max_length = 8000)
    skipped: bool = False

    @model_validator(mode = "after")
    def valid_answer(self):
        if self.skipped:
            self.answer = ""
        elif not self.answer.strip():
            raise ValueError("Enter or select an answer")
        return self


@router.get("")
def questions(
    thread_id: str = Query(min_length = 1, max_length = 256),
    _subject: str = Depends(get_current_subject),
    recover: bool = False,
):
    return {
        "questions": user_questions.list_questions(thread_id),
        "context": user_questions.question_context(thread_id, recover = recover),
    }


@router.post("/{question_id}/answer")
def answer_question(
    question_id: str,
    body: Answer,
    _subject: str = Depends(get_current_subject),
):
    rows = user_questions.list_questions(body.thread_id)
    current = next((q for q in rows if q["id"] == question_id), None)
    if current and sum(q["batch_id"] == current["batch_id"] for q in rows) > 1:
        raise HTTPException(
            status_code = 409, detail = "Submit all answers in the question batch together"
        )
    try:
        user_questions.submit_answer(body.thread_id, question_id, body.answer, body.skipped)
    except LookupError as exc:
        raise HTTPException(status_code = 404, detail = str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    return {"accepted": True}


class BatchItem(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    id: str = Field(min_length = 1, max_length = 128)
    answer: str = Field(default = "", max_length = 8000)
    skipped: bool = False


class BatchAnswers(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    thread_id: str = Field(min_length = 1, max_length = 256)
    answers: list[BatchItem] = Field(min_length = 1, max_length = 5)


@router.post("/batches/{batch_id}/answers")
def answer_batch(
    batch_id: str,
    body: BatchAnswers,
    _subject: str = Depends(get_current_subject),
):
    try:
        user_questions.submit_batch(
            body.thread_id, batch_id, [item.model_dump() for item in body.answers]
        )
    except LookupError as exc:
        raise HTTPException(status_code = 404, detail = str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    return {"accepted": True}
