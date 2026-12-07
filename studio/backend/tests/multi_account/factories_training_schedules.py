# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from .factory_base import Factory, seeder

MODEL = "training-schedule-matrix-model"


@seeder("training-schedule")
def seed_training_schedule(account) -> dict[str, str]:
    from storage import training_schedules_db
    from utils.account_context import run_as

    now = training_schedules_db.now_ms()
    schedule = run_as(
        account,
        training_schedules_db.create_schedule,
        {
            "id": "training-schedule-matrix",
            "ownerSubject": account.username,
            "status": training_schedules_db.PENDING,
            "startAt": now + 86_400_000,
            "startAtLocal": "2099-01-01T09:00",
            "timezone": "UTC",
            "modelName": MODEL,
            "projectName": None,
            "createdAt": now,
            "updatedAt": now,
        },
        {"model_name": MODEL},
    )
    return {"schedule_id": schedule["id"]}


FACTORIES = {
    "routes.training_schedules:DELETE:/{schedule_id}": Factory(
        "training-schedule", success = 204, absent = MODEL
    ),
}

SKIPPED: dict[str, str] = {}
