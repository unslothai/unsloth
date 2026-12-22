// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { listClawFiles } from "../api";
import { useClawView } from "../chat/use-claw-view";
import { SETTINGS_CARD } from "../settings/settings-ui";
import { onClawEffect, useClawStore } from "../store";
import type { ClawMemoryFile } from "../types";
import {
  FIELD_FILES,
  LEARNED_FILES,
  MEMORY_ICONS,
  memoryDescriptionKey,
  memoryTitleKey,
  orderedMemoryFiles,
} from "./memory-files";

export function MemoryList(): ReactElement {
  const t = useT();
  const { setPane } = useClawView();
  const [files, setFiles] = useState<ClawMemoryFile[] | null>(null);
  useEffect(() => {
    const load = () => {
      listClawFiles().then(
        (result) => setFiles(result.files),
        () => setFiles((current) => current ?? []),
      );
    };
    load();
    return onClawEffect((effect) => {
      if (effect.kind === "turnFinished") load();
    });
  }, []);
  if (!files) return <Spinner className="mx-auto my-6 size-4" />;
  const ordered = orderedMemoryFiles(files);
  const open = (file: string) => {
    useClawStore.setState({ memoryFile: file });
    setPane("memory");
  };
  return (
    <div className={SETTINGS_CARD} data-claw-memory-files="">
      {ordered.map((file) => {
        const lines = FIELD_FILES.includes(file.name)
          ? file.learned.map((line) => line.replace(/^[^:]{1,40}: /, ""))
          : file.learned;
        const learned = lines.join(" · ");
        const detail =
          learned ||
          t(
            LEARNED_FILES.includes(file.name)
              ? "claw.memory.empty"
              : memoryDescriptionKey(file.name),
          );
        return (
          <div key={file.name} className="py-0.5">
            <button
              type="button"
              onClick={() => open(file.name)}
              title={learned || undefined}
              data-claw-memory-file={file.name}
              className="group/file -mx-2.5 flex min-h-9 w-[calc(100%+1.25rem)] cursor-pointer items-center gap-3 rounded-xl px-2.5 py-1.5 text-left transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-muted/70"
            >
              <HugeiconsIcon
                icon={MEMORY_ICONS[file.name]}
                strokeWidth={1.75}
                className="size-icon shrink-0 text-muted-foreground transition-colors group-hover/file:text-foreground"
              />
              <span className="shrink-0 text-sm font-medium text-foreground">
                {t(memoryTitleKey(file.name))}
              </span>
              <span className="min-w-0 flex-1 truncate text-right text-xs text-muted-foreground">
                {detail}
              </span>
              <HugeiconsIcon
                icon={ChevronRightStandardIcon}
                strokeWidth={2}
                className="size-3.5 shrink-0 text-muted-foreground transition-colors group-hover/file:text-foreground rtl:rotate-180"
              />
            </button>
          </div>
        );
      })}
    </div>
  );
}
