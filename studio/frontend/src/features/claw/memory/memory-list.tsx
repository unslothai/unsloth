// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useCallback, useEffect, useRef, useState } from "react";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { listClawFiles } from "../api";
import { useClawView } from "../chat/use-claw-view";
import { useCardClass, useLibraryHost } from "../settings/library-host";
import { onClawEffect, useClawStore } from "../store";
import type { ClawMemoryFile } from "../types";
import { MemoryEditor } from "./claw-memory-pane";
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
  const host = useLibraryHost();
  const card = useCardClass();
  const [files, setFiles] = useState<ClawMemoryFile[] | null>(null);
  const [opened, setOpened] = useState<string | null>(null);
  const saveOpened = useRef<(() => Promise<boolean>) | null>(null);
  const load = useCallback(() => {
    listClawFiles().then(
      (result) => setFiles(result.files),
      () => setFiles((current) => current ?? []),
    );
  }, []);
  useEffect(() => {
    load();
    return onClawEffect((effect) => {
      if (effect.kind === "turnFinished") load();
    });
  }, [load]);
  if (!files) return <Spinner className="mx-auto my-6 size-4" />;
  const ordered = orderedMemoryFiles(files);
  const toggle = async (file: string) => {
    // Stays open while its text can't be saved.
    if (opened && saveOpened.current && !(await saveOpened.current())) return;
    setOpened(opened === file ? null : file);
    if (opened) load();
  };
  const open = (file: string) => {
    if (host) return void toggle(file);
    useClawStore.setState({ memoryFile: file });
    setPane("memory");
  };
  return (
    <div className={card} data-claw-memory-files="">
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
        const expanded = opened === file.name;
        return (
          <div key={file.name} className="py-0.5">
            <button
              type="button"
              onClick={() => open(file.name)}
              title={learned || undefined}
              aria-expanded={host ? expanded : undefined}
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
                {expanded ? null : detail}
              </span>
              <HugeiconsIcon
                icon={ChevronRightStandardIcon}
                strokeWidth={2}
                className={cn(
                  "size-3.5 shrink-0 text-muted-foreground transition group-hover/file:text-foreground",
                  expanded ? "rotate-90" : "rtl:rotate-180",
                )}
              />
            </button>
            {expanded ? <MemoryEditor file={file.name} saveRef={saveOpened} /> : null}
          </div>
        );
      })}
    </div>
  );
}
