// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Switch } from "@/components/ui/switch";
import { formatBytes } from "@/features/hub";
import {
  DOWNLOAD_KIND,
  downloadManager,
  jobKeyOf,
  scopedVariant,
  useDownloadManagerStore,
} from "@/features/hub/download-manager";
import { useT } from "@/i18n";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import {
  type RerankerSettings,
  loadRerankerSettings,
  updateRerankerSettings,
} from "../api/reranker";
import { SettingsRow } from "./settings-row";

const RERANKER_DOWNLOAD_SCOPE = "rag-reranker";

/** Turning it on saves the choice first, so a download that ends with Settings closed still takes effect. */
export function RerankerRow(): ReactElement {
  const t = useT();
  const [settings, setSettings] = useState<RerankerSettings | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setBusy(true);
    try {
      setSettings(await loadRerankerSettings());
      setError(null);
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : t("settings.general.rag.rerank.loadError"),
      );
    } finally {
      setBusy(false);
    }
  }, [t]);

  const job = useDownloadManagerStore((state) =>
    settings
      ? state.jobs[
          jobKeyOf(
            DOWNLOAD_KIND.MODEL,
            settings.repo,
            scopedVariant(RERANKER_DOWNLOAD_SCOPE),
          )
        ]
      : undefined,
  );
  const downloaded = settings?.downloaded ?? false;
  const downloading =
    !downloaded && (job?.state === "running" || job?.state === "cancelling");
  const finished = job?.state === "complete";

  // biome-ignore lint/correctness/useExhaustiveDependencies: a finished download changes what the server reports
  useEffect(() => {
    void refresh();
  }, [refresh, finished]);

  const startDownload = async (target: RerankerSettings) => {
    const outcome = await downloadManager.requestStart({
      kind: DOWNLOAD_KIND.MODEL,
      repoId: target.repo,
      variant: scopedVariant(RERANKER_DOWNLOAD_SCOPE),
      scopeId: RERANKER_DOWNLOAD_SCOPE,
      files: [target.file],
      inventoryKind: "gguf",
      expectedBytes: target.sizeBytes ?? 0,
      // The reranker is looked up in the Models folder only.
      downloadDir: null,
    });
    if (outcome === "conflict") {
      setError(t("settings.general.rag.downloadConflict"));
    } else if (outcome === "error") {
      setError(t("settings.general.rag.downloadFailed"));
    }
  };

  const toggle = async (on: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const next = await updateRerankerSettings(on);
      setSettings(next);
      if (on && !next.downloaded) await startDownload(next);
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : t("settings.general.rag.rerank.saveError"),
      );
    } finally {
      setBusy(false);
    }
  };

  const unfinished =
    Boolean(settings?.enabled) && !downloaded && !downloading && !busy;
  const problem =
    error ?? (unfinished ? t("settings.general.rag.rerank.unfinished") : null);
  const total = job?.expectedBytes || settings?.sizeBytes || 0;

  return (
    <SettingsRow
      label={t("settings.general.rag.rerank.label")}
      hint={t("settings.general.rag.rerank.hint")}
      description={
        <span className="flex flex-col gap-1">
          <span>{t("settings.general.rag.rerank.description")}</span>
          {downloading && job ? (
            <span className="flex flex-col gap-1.5">
              <span>
                {t("settings.general.rag.rerank.downloading", {
                  done: formatBytes(job.downloadedBytes),
                  total: formatBytes(total),
                })}
              </span>
              <Progress
                value={Math.round(job.fraction * 100)}
                className="h-1.5 w-[calc(160px*var(--ui-space-scale,1))]"
              />
            </span>
          ) : settings?.sizeBytes && !downloaded ? (
            <span>
              {t("settings.general.rag.rerank.downloadSize", {
                size: formatBytes(settings.sizeBytes),
              })}
            </span>
          ) : null}
        </span>
      }
      below={
        problem && !downloading ? (
          <span className="flex items-center gap-2">
            <span className="max-w-[calc(300px*var(--ui-space-scale,1))] text-right text-xs text-destructive">
              {problem}
            </span>
            {downloaded ? null : (
              <Button
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => void (settings ? toggle(true) : refresh())}
              >
                {t("settings.general.rag.rerank.retry")}
              </Button>
            )}
          </span>
        ) : undefined
      }
    >
      <Switch
        checked={Boolean(settings?.enabled) && downloaded}
        disabled={!settings || busy || downloading}
        onCheckedChange={(on) => void toggle(on)}
        aria-label={t("settings.general.rag.rerank.label")}
      />
    </SettingsRow>
  );
}
