// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import type { ReactElement } from "react";
import { parseExternalModelId } from "@/features/chat";
import { useT } from "@/i18n";
import { MODEL_GONE_TEXT, useModelName } from "../pickers";
import type { ClawJob } from "../types";

/** The model a job was given, after its schedule. Without one it follows the agent and says nothing. */
export function JobModel({ job }: { job: Pick<ClawJob, "model" | "model_problem"> }): ReactElement | null {
  const t = useT();
  const name = useModelName(job.model);
  if (!job.model) return null;
  return (
    <>
      {" · "}
      {job.model_problem ? (
        <span className={MODEL_GONE_TEXT} data-claw-model-gone="">
          {t("claw.jobs.modelMissing")}
        </span>
      ) : (
        <span title={name}>{parseExternalModelId(job.model)?.modelId ?? name}</span>
      )}
    </>
  );
}
