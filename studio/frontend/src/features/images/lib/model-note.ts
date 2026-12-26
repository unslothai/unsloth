// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  artifactForRepoId,
  type CatalogGroup,
  IMAGE_CATALOG,
} from "../../model-picker/components/model-selector/model-catalog.ts";
import { DEFAULT_GEN, defaultsFor } from "../image-generation-defaults.ts";

export interface ModelNote {
  creates: boolean;
  edits: boolean;
  steps?: number;
}

export function imageModelNote(
  repoId: string,
  catalog: CatalogGroup[] = IMAGE_CATALOG,
  published?: { steps: number; note?: string } | null,
): ModelNote | string | undefined {
  const group = artifactForRepoId(repoId, catalog)?.group;
  if (!group) return undefined;
  if (published?.note) return published.note;
  const about = group.description.toLowerCase();
  const recipe = published ?? defaultsFor(repoId);
  const edits = about.includes("editing");
  return {
    creates: !edits || about.startsWith("text-to-image"),
    edits,
    steps: recipe === DEFAULT_GEN ? undefined : recipe.steps,
  };
}
