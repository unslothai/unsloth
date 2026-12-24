// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n";
import { toast } from "sonner";
import type { MovedFiles } from "../types";

const SHOWN = 3;
const baseName = (path: string) => path.slice(path.lastIndexOf("/") + 1);

function names(all: string[]): string {
  const rest = all.length - SHOWN;
  return all.slice(0, SHOWN).join(", ") + (rest > 0 ? ` +${rest}` : "");
}

export function reportMovedFiles(moved: MovedFiles[]): void {
  const kept = moved.flatMap((files) => files.kept);
  const renames = moved.flatMap((files) =>
    Object.entries(files.renamed).map(([from, to]) => `${baseName(from)} → ${baseName(to)}`),
  );
  if (renames.length > 0) {
    toast.info(translate("shell.toast.filesRenamed", { names: names(renames) }), {
      description: translate("shell.toast.filesRenamedDescription"),
      duration: 10_000,
    });
  }
  if (kept.length > 0) {
    toast.info(translate("shell.toast.filesKept", { names: names(kept.map(baseName)) }), {
      description: translate(
        moved.some((files) => files.ownFolder)
          ? "shell.toast.filesKeptOwnFolder"
          : "shell.toast.filesKeptDescription",
      ),
      duration: 10_000,
    });
  }
}
