// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import { notifyChatProjectsUpdated, pickAndImportChats } from "@/features/chat";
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
import {
  type ImportableApp,
  importOutcome,
  importableApps,
} from "./lib/importable";

export type ImportApp = ExternalImportSource | "llamacpp";

export const IMPORT_APP_LABELS: Record<ImportApp, string> = {
  ...EXTERNAL_IMPORT_LABELS,
  llamacpp: "llama.cpp",
};

export type ChatImport = {
  apps: ImportableApp<ImportApp>[];
  left: ReadonlySet<ImportApp>;
  phase: "idle" | "importing" | "done";
  problem: string | null;
  toggle: (source: ImportApp) => void;
  start: () => void;
  guideOpen: boolean;
  setGuideOpen: (open: boolean) => void;
  chooseFile: () => void;
};

export function useChatImport(onStart: () => void): ChatImport {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const [apps, setApps] = useState<ChatImport["apps"]>([]);
  const [left, setLeft] = useState<ChatImport["left"]>(new Set());
  const [phase, setPhase] = useState<ChatImport["phase"]>("idle");
  const [problem, setProblem] = useState<string | null>(null);
  const [guideOpen, setGuideOpen] = useState(false);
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
    void Promise.all([
      loadExternalImportOverview(),
      Promise.all(
        EXTERNAL_IMPORT_SOURCES.map(async (source) => [
          source,
          await loadExternalImportStatus(source).catch(() => null),
        ]),
      ),
      loadExternalImportStatus("llamacpp").catch(() => null),
    ]).then(
      ([overview, statuses, llamaCpp]) => {
        if (cancelled) return;
        setApps([
          ...importableApps(
            EXTERNAL_IMPORT_SOURCES,
            Object.fromEntries(statuses),
            overview.sources,
          ),
          ...(llamaCpp?.available
            ? [{ source: "llamacpp" as const, chats: 0 }]
            : []),
        ]);
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [isOwner]);

  const toggle = useCallback(
    (source: ImportApp) =>
      setLeft((current) => {
        const next = new Set(current);
        if (!next.delete(source)) next.add(source);
        return next;
      }),
    [],
  );

  const start = async () => {
    onStart();
    const chosen = apps.filter((app) => !left.has(app.source));
    const onDisk = chosen.flatMap(({ source }) =>
      source === "llamacpp" ? [] : [source],
    );
    if (onDisk.length === 0) {
      setGuideOpen(true);
      return;
    }
    setPhase("importing");
    setProblem(null);
    const failed: string[] = [];
    const partial: string[] = [];
    for (const source of onDisk) {
      try {
        const outcome = importOutcome(await importExternalChats(source));
        if (outcome === "failed") failed.push(EXTERNAL_IMPORT_LABELS[source]);
        if (outcome === "partial") partial.push(EXTERNAL_IMPORT_LABELS[source]);
        notifyChatProjectsUpdated();
      } catch {
        failed.push(EXTERNAL_IMPORT_LABELS[source]);
      }
    }
    const message = [
      failed.length > 0 &&
        t("onboarding.import.failed", { sources: failed.join(", ") }),
      partial.length > 0 &&
        t("onboarding.import.partial", { sources: partial.join(", ") }),
    ]
      .filter(Boolean)
      .join(" ");
    if (mounted.current) {
      setProblem(message || null);
      setPhase("done");
      setGuideOpen(onDisk.length < chosen.length);
    } else if (message) toast.error(message);
    else
      toast.success(t("onboarding.import.doneTitle"), {
        description: t("onboarding.import.doneBody"),
      });
  };

  return {
    apps,
    left,
    phase,
    problem,
    toggle,
    start: () => void start(),
    guideOpen,
    setGuideOpen,
    chooseFile: () => void pickAndImportChats({}),
  };
}
