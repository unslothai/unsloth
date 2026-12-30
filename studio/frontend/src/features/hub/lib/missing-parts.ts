// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CachedInventoryRow, LocalInventoryRow, ModelPart } from "../inventory";

const PART_NAMES: Record<ModelPart, string> = {
  model: "model weights",
  text_encoder: "text encoder",
  vae: "VAE",
  settings: "settings",
};

type PartRow = Pick<
  CachedInventoryRow | LocalInventoryRow,
  "partial" | "downloading" | "missingParts" | "partOf" | "repoId"
>;

/** "Missing: text encoder, VAE", for a repository that holds only parts of a model. */
export function missingPartsLabel(row: PartRow): string | null {
  if (!row.partial || row.downloading || !row.missingParts?.length) return null;
  return `Missing: ${row.missingParts.map((part) => PART_NAMES[part]).join(", ")}`;
}

export function missingPartsHint(row: PartRow): string | null {
  const missing = missingPartsLabel(row);
  if (!missing) return null;
  const other = row.partOf && row.partOf.toLowerCase() !== row.repoId?.toLowerCase();
  return `${other ? `Files of ${row.partOf}. ` : ""}${missing}. Open it to download the rest.`;
}

const OWN_FILES_INCOMPLETE =
  "Some files of this model are missing or not complete. Copy or download it again.";

/** Why a person's own file or folder cannot run, for its row and its page. */
export function ownFileRowProblem(
  row: CachedInventoryRow | LocalInventoryRow,
): string | null {
  if (row.kind !== "local" || row.source === "hf_cache") return null;
  return row.problem ?? (row.partial ? OWN_FILES_INCOMPLETE : null);
}
