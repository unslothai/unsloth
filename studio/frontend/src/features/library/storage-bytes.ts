// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LibraryItem } from "./api";

function diskSource(id: string): string {
  const [source, origin] = id.split(":", 2);
  return source === "model" ? `${source}:${origin}` : source!;
}

export function bytesOnDisk(
  item: Pick<LibraryItem, "id" | "storageBytes" | "sizeBytes" | "sandboxBytes">,
  sources: ReadonlySet<string> | null,
): number {
  const total = item.storageBytes ?? item.sizeBytes ?? 0;
  if (!sources) return total;
  const sandbox = item.sandboxBytes ?? 0;
  return (sources.has(diskSource(item.id)) ? total - sandbox : 0) + (sources.has("sandbox") ? sandbox : 0);
}
