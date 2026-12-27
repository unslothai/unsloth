// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  artifactForRepoId,
  type CatalogGroup,
  IMAGE_CATALOG,
} from "../../model-picker/components/model-selector/model-catalog.ts";
import { DEFAULT_GEN, defaultsFor } from "../image-generation-defaults.ts";

export function imageModelNote(
  repoId: string,
  catalog: CatalogGroup[] = IMAGE_CATALOG,
  published?: { steps: number; note?: string } | null,
): string | undefined {
  const group = artifactForRepoId(repoId, catalog)?.group;
  if (!group) return undefined;
  if (published?.note) return published.note;
  const about = group.description.toLowerCase();
  const creates = about.startsWith("text-to-image");
  const what = !about.includes("editing") ? "Creates" : creates ? "Creates and edits" : "Edits";
  const recipe = published ?? defaultsFor(repoId);
  return recipe === DEFAULT_GEN ? what : `${what}, ${recipe.steps} steps`;
}
