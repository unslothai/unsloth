// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactElement, useEffect, useState } from "react";
import { SettingsSection } from "@/features/settings";
import { KIND_ICONS, KIND_ICON_CLASS, fileKind } from "@/features/library";
import { useLocale, useT } from "@/i18n";
import { useTimeFormat } from "@/lib/time-format";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { clawWorkspaceFileUrl, listClawMadeFiles } from "../api";
import { downloadClawFile, sizeLabel } from "../file-download";
import { SETTINGS_CARD } from "../settings/settings-ui";
import { onClawEffect, useClawStore } from "../store";
import { clawTime } from "../time-zone";
import type { ClawMadeFile } from "../types";

const RECENT = 5;

/** The latest files the agent made; a press downloads one, and the Library has them all. */
export function MadeFiles(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const name =
    useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [files, setFiles] = useState<ClawMadeFile[] | null>(null);
  const navigate = useNavigate();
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
  const save = (file: ClawMadeFile) => {
    const url = clawWorkspaceFileUrl(file.path);
    const failed = () =>
      toast.error(t("claw.memory.fileFailed", { file: file.name }));
    downloadClawFile(url, file.name).then((done) => done || failed(), failed);
  };
  return (
    // With the heading's own leading, as much space as the line above it has over it.
    <div className="pt-6" data-claw-made-files="">
      <SettingsSection title={t("claw.panel.files")}>
        <div className={cn("mt-2", SETTINGS_CARD)}>
          {files.length === 0 ? (
            <p className="py-3 text-sm text-muted-foreground">{t("claw.memory.noFiles", { name })}</p>
          ) : null}
          {files.slice(0, RECENT).map((file) => {
            const kind = fileKind({ name: file.name, contentType: file.mime });
            return (
              <div key={file.path} className="py-0.5">
                <button
                  type="button"
                  onClick={() => save(file)}
                  title={[t("claw.message.download", { name: file.path }), sizeLabel(file.size)]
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
