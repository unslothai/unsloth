// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isHubRepoId,
  modelDisplayName,
  publicModelId,
} from "../features/hub/lib/model-identity.ts";
import { loadedTransformerPrecisionLabel } from "./resolved-precision.ts";

export interface MediaName {
  name: string;
  quant: string | null;
  full: string;
}

const MODEL_FILE = /\.(?:gguf|safetensors|sft|ckpt|pth?)$/i;
const plain = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, "_");

const fromHub = (id: string) => isHubRepoId(publicModelId(id));

/** The repository, or the file when the model lies in a folder: "Models" names no model. */
export function mediaModelName(
  id: string,
  filename?: string | null,
  quant?: string | null,
): MediaName {
  const file = filename?.replace(/\\/g, "/").split("/").pop() ?? "";
  const stem = file.replace(MODEL_FILE, "");
  const name = fromHub(id) || !stem ? modelDisplayName(id) : stem;
  const kept = quant && !plain(name).includes(plain(quant)) ? quant : null;
  return { name, quant: kept, full: [id, file].filter(Boolean).join("\n") };
}

export type LoadedMedia = Parameters<typeof loadedTransformerPrecisionLabel>[0] & {
  repo_id?: string | null;
  display_repo_id?: string | null;
  gguf_filename?: string | null;
};

export function loadedMediaName(
  status: LoadedMedia | null | undefined,
): MediaName | null {
  const id = status?.display_repo_id ?? status?.repo_id;
  if (!status?.loaded || !id) return null;
  const precision = loadedTransformerPrecisionLabel(status);
  return mediaModelName(
    id,
    status.gguf_filename,
    precision?.replace(/^GGUF · /, ""),
  );
}

/** The loaded model as its row in the model list is called: a file in a folder is a row of its own. */
export function loadedMediaId(
  status: LoadedMedia | null | undefined,
): string | undefined {
  const id = status?.display_repo_id ?? status?.repo_id;
  if (!status?.loaded || !id) return undefined;
  const file = status.gguf_filename;
  if (!file || fromHub(id) || id.endsWith(file)) return id;
  return `${id.replace(/[\\/]+$/, "")}${id.includes("\\") ? "\\" : "/"}${file}`;
}
