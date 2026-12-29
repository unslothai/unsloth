// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { isPortableDesktop } from "@/lib/api-base";
import { restartPortable } from "@/lib/portable-desktop";
import { type ReactElement, useCallback, useEffect, useState } from "react";

const POLL_MS = 700;

type UpdateJob = {
  state: "idle" | "running" | "ready" | "error";
  phase?: "download" | "unpack" | "check";
  done?: number;
  total?: number;
  version?: string;
  message?: string;
};

type Offer = { version: string | null; error: string | null };

async function json<T>(path: string, method = "GET"): Promise<T> {
  const response = await authFetch(path, { method });
  if (!response.ok) throw new Error(String(response.status));
  return (await response.json()) as T;
}

export function PortableUpdate(): ReactElement {
  const t = useT();
  const [job, setJob] = useState<UpdateJob>({ state: "idle" });
  const [offer, setOffer] = useState<Offer | null>(null);

  const refresh = useCallback(
    () => json<UpdateJob>("/api/studio/portable-update").then(setJob),
    [],
  );

  useEffect(() => {
    const look = async () => {
      // Only the owner can update, and others get no offer.
      if (!(await refresh().then(() => true, () => false))) return;
      const status = await json<{
        latest_version: string | null;
        update_available: boolean;
        error: string | null;
      }>("/api/studio/update-status").catch(() => null);
      setOffer({
        version: status?.update_available ? status.latest_version : null,
        // Without a version nothing was compared, for example with update checks switched off.
        error: status?.latest_version ? status.error : "unknown",
      });
    };
    void look();
  }, [refresh]);

  useEffect(() => {
    if (job.state !== "running") return;
    const timer = window.setInterval(() => refresh().catch(() => undefined), POLL_MS);
    return () => window.clearInterval(timer);
  }, [job.state, refresh]);

  const start = () => {
    setJob({ state: "running", phase: "download" });
    json<UpdateJob>("/api/studio/portable-update", "POST").then(setJob, () =>
      setJob({ state: "error", message: t("settings.about.update.portableOffline") }),
    );
  };

  const percent = job.total ? Math.floor((100 * (job.done ?? 0)) / job.total) : 0;
  let line: string | null = null;
  if (job.state === "error") {
    line = job.message ?? null;
  } else if (job.state === "ready") {
    line = t("settings.about.update.portableReady", { version: job.version ?? "" });
  } else if (job.state === "running") {
    line =
      job.phase === "check"
        ? t("settings.about.update.portableChecking")
        : t(
            job.phase === "unpack"
              ? "settings.about.update.portableUnpacking"
              : "settings.about.update.portableDownloading",
            { percent },
          );
  } else if (offer && !offer.version) {
    line = t(
      offer.error
        ? "settings.about.update.portableOffline"
        : "settings.about.update.portableCurrent",
    );
  }

  return (
    <div className="flex flex-col items-start gap-3" data-testid="portable-update">
      <p className="text-xs text-muted-foreground leading-relaxed">
        {t("settings.about.update.portableIntro")}
      </p>
      {line ? (
        <p role="status" className="text-xs text-foreground leading-relaxed">
          {line}
        </p>
      ) : null}
      {offer?.version && (job.state === "idle" || job.state === "error") ? (
        <Button size="sm" variant="primary" onClick={start}>
          {t("settings.about.update.portableUpdate", { version: offer.version })}
        </Button>
      ) : null}
      {job.state === "ready" && isPortableDesktop ? (
        <Button size="sm" variant="primary" onClick={() => void restartPortable()}>
          {t("settings.about.update.portableRestart")}
        </Button>
      ) : null}
    </div>
  );
}
