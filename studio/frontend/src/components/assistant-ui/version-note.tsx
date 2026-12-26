// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { decodeSegment } from "./sandbox-files";
import type { SandboxImageState } from "./use-sandbox-image";

export function VersionNote({ state, url }: { state: SandboxImageState; url: string | null }) {
  const t = useT();
  if (state.status !== "loaded" || !state.later || !url) return null;
  const name = decodeSegment(url.split("?")[0].split("/").at(-1) ?? "");
  return (
    <span className="mt-1 block text-xs text-muted-foreground">{t("linkMenu.versionNotKept", { name })}</span>
  );
}
