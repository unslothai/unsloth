// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { type FormEvent, type ReactElement, useEffect, useState } from "react";
import { tokenLimitErrorText } from "./error-text";
import { formatReset, meterToShow, usedPercent } from "./limit";
import { allowExtraReply, refreshTokenLimit, useTokenLimit } from "./store";

const DISMISSED_KEY = "unsloth_token_limit_dismissed";

function ExtraReplyDialog({
  resets,
  hasPassword,
  onClose,
}: {
  resets: string;
  hasPassword: boolean;
  onClose: () => void;
}) {
  const t = useT();
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const allow = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    try {
      await allowExtraReply(password || undefined);
      onClose();
    } catch (cause) {
      setError(tokenLimitErrorText(cause));
      setBusy(false);
    }
  };

  return (
    <Dialog open={true} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent className="sm:max-w-sm">
        <form onSubmit={allow}>
          <DialogHeader>
            <DialogTitle>{t("tokenLimit.onceTitle")}</DialogTitle>
            <DialogDescription>
              {t("tokenLimit.onceBody", { time: resets })}
            </DialogDescription>
          </DialogHeader>
          {hasPassword ? (
            <Input
              type="password"
              autoComplete="off"
              autoFocus={true}
              required={true}
              aria-label={t("settings.general.password")}
              placeholder={t("settings.general.password")}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              className="mt-4"
            />
          ) : null}
          {error ? (
            <p role="alert" className="mt-2 text-xs text-destructive">
              {error}
            </p>
          ) : null}
          <DialogFooter className="mt-5">
            <Button
              type="button"
              variant="outline"
              disabled={busy}
              onClick={onClose}
            >
              {t("common.cancel")}
            </Button>
            <Button type="submit" variant="dark" disabled={busy}>
              {t("tokenLimit.once")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/** Above the composer from 80%, and once the limit is reached. */
export function LimitBanner(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  const limit = useTokenLimit();
  const [asking, setAsking] = useState(false);
  const [dismissed, setDismissed] = useState(() =>
    localStorage.getItem(DISMISSED_KEY),
  );
  const running = useChatRuntimeStore((s) =>
    Object.values(s.runningByThreadId).some(Boolean),
  );
  useEffect(() => {
    if (!running) void refreshTokenLimit();
  }, [running]);

  const meter = meterToShow(limit);
  if (!(limit && meter)) return null;
  const period = String(limit.resets_at);
  if (!meter.reached && dismissed === period) return null;

  const time = formatReset(limit, locale);
  const scope =
    meter.scope === "all"
      ? ""
      : `${t(meter.scope === "local" ? "settings.connectors.kindLocal" : "tokenLimit.cloudModels")}: `;
  const percent = (usedPercent(meter) / 100).toLocaleString(locale, {
    style: "percent",
  });
  const ready = meter.reached && limit.extra_reply === "ready";

  return (
    <div
      role="status"
      className={cn(
        "mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-3 py-2 text-xs leading-relaxed",
        meter.reached && !ready
          ? "bg-amber-500/10 text-amber-900 dark:text-amber-200"
          : "bg-muted text-muted-foreground",
      )}
    >
      <span className="min-w-0 flex-1 text-pretty">
        {ready
          ? t("tokenLimit.ready")
          : scope +
            t(meter.reached ? "tokenLimit.reachedNotice" : "tokenLimit.near", {
              percent,
              time,
            })}
      </span>
      {meter.reached ? (
        limit.extra_reply === "available" ? (
          <button
            type="button"
            className="shrink-0 cursor-pointer font-medium text-foreground underline underline-offset-2"
            onClick={() => setAsking(true)}
          >
            {t("tokenLimit.once")}
          </button>
        ) : null
      ) : (
        <button
          type="button"
          className="shrink-0 cursor-pointer underline underline-offset-2 hover:text-foreground"
          onClick={() => {
            localStorage.setItem(DISMISSED_KEY, period);
            setDismissed(period);
          }}
        >
          {t("settings.resources.gpu.dismissNotice")}
        </button>
      )}
      {asking ? (
        <ExtraReplyDialog
          resets={time}
          hasPassword={limit.has_password}
          onClose={() => setAsking(false)}
        />
      ) : null}
    </div>
  );
}
