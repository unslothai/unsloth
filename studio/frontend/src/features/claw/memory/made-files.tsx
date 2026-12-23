// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { LibrariesIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactElement, useEffect, useState } from "react";
import { SettingsSection } from "@/features/settings";
import { KIND_ICONS, KIND_ICON_CLASS, fileKind } from "@/features/library";
import { useLocale, useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { clawWorkspaceFileUrl, listClawMadeFiles } from "../api";
import { openClawFile, sizeLabel } from "../file-download";
import { useCardClass } from "../settings/library-host";
import { onClawEffect, useClawStore } from "../store";
import { clawTime } from "../time-zone";
import type { ClawMadeFile } from "../types";

const RECENT = 5;

/** In the Settings dialog: the files themselves are in the Library. */
export function LibraryFilesLink({ onOpen }: { onOpen: () => void }): ReactElement {
  const t = useT();
  const navigate = useNavigate();
  return (
    <SettingsSection title={t("claw.panel.files")}>
      <button
        type="button"
        onClick={() => {
          onOpen();
          void navigate({ to: "/library", search: { show: "agent" } });
        }}
        className="group/file -mx-2.5 mt-2 flex min-h-9 w-[calc(100%+1.25rem)] cursor-pointer items-center gap-3 rounded-xl px-2.5 py-1.5 text-left transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-muted/70"
        data-claw-all-files=""
      >
        <HugeiconsIcon
          icon={LibrariesIcon}
          strokeWidth={1.75}
          className="size-icon shrink-0 text-muted-foreground transition-colors group-hover/file:text-foreground"
        />
        <span className="min-w-0 flex-1 truncate text-sm font-medium text-foreground">
          {t("claw.memory.allInLibrary")}
        </span>
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          strokeWidth={2}
          className="size-3.5 shrink-0 text-muted-foreground transition-colors group-hover/file:text-foreground rtl:rotate-180"
        />
      </button>
    </SettingsSection>
  );
}

export function MadeFiles(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const name =
    useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [files, setFiles] = useState<ClawMadeFile[] | null>(null);
  const navigate = useNavigate();
  const card = useCardClass();
  useEffect(() => {
    const load = () => {
      listClawMadeFiles().then(
        (result) => setFiles(result.files),
        () => setFiles((current) => current ?? []),
      );
    };
    load();
    return onClawEffect((effect) => {
      if (effect.kind === "turnFinished" || effect.kind === "jobsChanged")
        load();
    });
  }, []);
  if (!files) return null;
  const open = (file: ClawMadeFile) => {
    void openClawFile(clawWorkspaceFileUrl(file.path), file.name, file.mime).then((shown) => {
      // The list it was opened from stays, now as the popup.
      if (shown) useClawStore.setState({ summaryPopup: true });
    });
  };
  return (
    <div className="pt-6" data-claw-made-files="">
      <SettingsSection title={t("claw.panel.files")}>
        <div className={cn("mt-2", card)}>
          {files.length === 0 ? (
            <p className="py-3 text-sm text-muted-foreground">{t("claw.memory.noFiles", { name })}</p>
          ) : null}
          {files.slice(0, RECENT).map((file) => {
            const kind = fileKind({ name: file.name, contentType: file.mime });
            return (
              <div key={file.path} className="py-0.5">
                <button
                  type="button"
                  onClick={() => open(file)}
                  title={[t("claw.message.open", { name: file.path }), sizeLabel(file.size)]
                    .filter(Boolean)
                    .join(" · ")}
                  className="group/file -mx-2.5 flex min-h-9 w-[calc(100%+1.25rem)] cursor-pointer items-center gap-3 rounded-xl px-2.5 py-1.5 text-left transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-muted/70"
                >
                  <HugeiconsIcon
                    icon={KIND_ICONS[kind]}
                    strokeWidth={1.75}
                    className={cn("size-icon shrink-0 text-muted-foreground", KIND_ICON_CLASS[kind])}
                  />
                  <span className="min-w-0 flex-1 truncate text-sm font-medium text-foreground">{file.name}</span>
                  <span className="shrink-0 text-xs text-muted-foreground tabular-nums">
                    {clawTime(file.at, zone, locale)}
                  </span>
                </button>
              </div>
            );
          })}
          {files.length > RECENT ? (
            <button
              type="button"
              onClick={() => void navigate({ to: "/library", search: { show: "agent" } })}
              className="cursor-pointer py-3 text-center text-ui-13 text-muted-foreground transition-colors hover:text-foreground"
              data-claw-all-files=""
            >
              {t("claw.memory.allInLibrary")}
            </button>
          ) : null}
        </div>
      </SettingsSection>
    </div>
  );
}
