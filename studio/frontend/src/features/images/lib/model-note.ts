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

const groupEdits = ({ description }: CatalogGroup) => /editing/i.test(description);

export function modelEdits(repoId: string, catalog: CatalogGroup[]): boolean {
  const group = artifactForRepoId(repoId, catalog)?.group;
  return group !== undefined && groupEdits(group);
}

export function imageModelNote(
  repoId: string,
  catalog: CatalogGroup[] = IMAGE_CATALOG,
  published?: { steps: number; note?: string } | null,
): ModelNote | string | undefined {
  const group = artifactForRepoId(repoId, catalog)?.group;
  if (!group) return undefined;
  if (published?.note) return published.note;
  const edits = groupEdits(group);
  const recipe = published ?? defaultsFor(repoId);
  return {
    creates: !edits || /^text-to-image/i.test(group.description),
    edits,
    steps: recipe === DEFAULT_GEN ? undefined : recipe.steps,
  };
}
