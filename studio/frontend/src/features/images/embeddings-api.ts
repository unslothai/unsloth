// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Keep out of eager chat chunk.
import { authFetch } from "@/features/auth";
import { parseJson } from "./api";

export interface DiffusionEmbeddingInfo {
  id: string;
  trigger: string;
  kind: string | null;
  vectors: number;
  size_bytes: number;
}

export async function listDiffusionEmbeddings(
  family: string,
): Promise<{ embeddings: DiffusionEmbeddingInfo[]; embeddings_dir?: string }> {
  const data = await parseJson<{ embeddings: DiffusionEmbeddingInfo[]; embeddings_dir?: string }>(
    await authFetch(`/api/models/diffusion-embeddings?family=${encodeURIComponent(family)}`),
  );
  return { embeddings: data.embeddings ?? [], embeddings_dir: data.embeddings_dir };
}
