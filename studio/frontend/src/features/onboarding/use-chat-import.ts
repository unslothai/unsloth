// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import { notifyChatProjectsUpdated } from "@/features/chat";
import {
  EXTERNAL_IMPORT_LABELS,
  EXTERNAL_IMPORT_SOURCES,
  type ExternalImportSource,
  importExternalChats,
  loadExternalImportOverview,
  loadExternalImportStatus,
} from "@/features/settings/api/external-import";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useCallback, useEffect, useRef, useState } from "react";
import { type ImportableApp, importableApps } from "./lib/importable";

export type ChatImport = {
  apps: ImportableApp<ExternalImportSource>[];
  left: ReadonlySet<ExternalImportSource>;
  phase: "idle" | "importing" | "done";
  problem: string | null;
  toggle: (source: ExternalImportSource) => void;
  start: () => void;
};

/** Held by the dialog, not its first page: an import goes on while the user moves through setup. */
export function useChatImport(onStart: () => void): ChatImport {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const [apps, setApps] = useState<ChatImport["apps"]>([]);
  const [left, setLeft] = useState<ChatImport["left"]>(new Set());
  const [phase, setPhase] = useState<ChatImport["phase"]>("idle");
  const [problem, setProblem] = useState<string | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    if (!isOwner) return;
    let cancelled = false;
    // Shown once all have answered, so the page moves once.
    void Promise.all([
      loadExternalImportOverview(),
      Promise.all(
        EXTERNAL_IMPORT_SOURCES.map(async (source) => [
          source,
          await loadExternalImportStatus(source).catch(() => null),
        ]),
      ),
    ]).then(
      ([overview, statuses]) => {
        if (cancelled) return;
        setApps(
          importableApps(
            EXTERNAL_IMPORT_SOURCES,
            Object.fromEntries(statuses),
            overview.sources,
          ),
        );
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [isOwner]);

  const toggle = useCallback(
    (source: ExternalImportSource) =>
      setLeft((current) => {
        const next = new Set(current);
        if (!next.delete(source)) next.add(source);
        return next;
      }),
    [],
  );

  const start = async () => {
    onStart();
    setPhase("importing");
    setProblem(null);
    const failed: string[] = [];
    // One at a time: the server runs one import at once anyway.
    for (const { source } of apps.filter((app) => !left.has(app.source))) {
      try {
        await importExternalChats(source);
        notifyChatProjectsUpdated();
      } catch {
        failed.push(EXTERNAL_IMPORT_LABELS[source]);
      }
    }
    const message =
      failed.length > 0
        ? t("onboarding.import.failed", { sources: failed.join(", ") })
        : null;
    if (mounted.current) {
      setProblem(message);
      setPhase("done");
    } else if (message) toast.error(message);
    else
      toast.success(t("onboarding.import.doneTitle"), {
        description: t("onboarding.import.doneBody"),
      });
  };

  return { apps, left, phase, problem, toggle, start: () => void start() };
}
