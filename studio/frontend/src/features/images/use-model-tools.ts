// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import type { CatalogGroup } from "../model-picker/components/model-selector/model-catalog.ts";
import { getImageModelTools } from "./api";
import { WORKFLOW_TABS, type WorkflowId, workflowTabsFor } from "./workflows";

type ModelTools = Record<string, string[]>;

export function missingTool(
  workflows: readonly string[] | undefined,
  workflow: WorkflowId,
): string | null {
  if (
    !workflows ||
    workflow === "create" ||
    workflowTabsFor(workflows).includes(workflow)
  )
    return null;
  return `No ${WORKFLOW_TABS.find((tab) => tab.id === workflow)?.label}`;
}

export function useModelTools(
  catalog: CatalogGroup[],
  wanted: boolean,
): ModelTools | null {
  const [known, setKnown] = useState<{
    catalog: CatalogGroup[];
    tools: ModelTools;
  } | null>(null);
  const ready = known?.catalog === catalog;
  useEffect(() => {
    if (!wanted || ready) return;
    let stale = false;
    const ids = catalog.flatMap((group) => [
      group.canonicalId,
      ...(group.aliases ?? []),
      ...group.artifacts.map(({ repoId }) => repoId),
    ]);
    getImageModelTools([...new Set(ids)]).then(
      (tools) => {
        if (!stale) setKnown({ catalog, tools });
      },
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [catalog, wanted, ready]);
  return ready ? known.tools : null;
}
