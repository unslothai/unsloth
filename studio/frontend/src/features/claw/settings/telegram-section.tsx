// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { CheckmarkCircle02Icon, Copy01Icon, TelegramIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import QRCode from "react-qr-code";
import { toast } from "sonner";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { openLink } from "@/lib/open-link";
import {
  cancelTelegramPairing,
  removeTelegramToken,
  setTelegramToken,
  startTelegramPairing,
  unpairTelegram,
} from "../api";
import { refreshClawStatus, useClawStore } from "../store";
import type { ClawPairing, ClawSettings, DeepPartial } from "../types";
import { SettingsRow, SettingsSection } from "./settings-ui";

function Confirm({
  open,
  onOpenChange,
  title,
  body,
  confirmLabel,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  body: string;
  confirmLabel: string;
  onConfirm: () => void;
}): ReactElement {
  const t = useT();
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent className="gap-5 p-7 ring-0">
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription className="text-pretty leading-relaxed">{body}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel variant="muted">{t("common.cancel")}</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={onConfirm}>
            {confirmLabel}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

function countdown(expiresAt: number | null, now: number): string {
  if (!expiresAt) return "";
  const seconds = Math.max(0, Math.round((expiresAt - now) / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

/** The steps for pairing: open the bot (link or QR) and send the code, which the link does. */
export function TelegramPairingCard({
  pairing,
  onRetry,
}: {
  pairing: ClawPairing;
  onRetry: () => void;
}): ReactElement {
  const t = useT();
  const [now, setNow] = useState(() => Date.now());
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (pairing.state !== "waiting") return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [pairing.state]);
  const bot = pairing.bot_username ?? "";
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const message = `/pair ${pairing.code ?? ""}`;
  if (pairing.state === "paired") {
    return (
      <div className="flex items-center gap-2.5 px-5 py-4 text-ui-15" data-claw-pairing="paired">
        <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-5 text-emerald-600" />
        {t("claw.settings.pairing.paired", { bot })}
      </div>
    );
  }
  if (pairing.state !== "waiting" && pairing.state !== "saving") {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 text-ui-14" data-claw-pairing={pairing.state}>
        <span className="text-muted-foreground">
          {pairing.state === "expired"
            ? t("claw.settings.pairing.expired")
            : t("claw.settings.pairing.failed", { error: pairing.error ?? "" })}
        </span>
        <Button size="sm" variant="outline" onClick={onRetry}>
          {t("claw.settings.pairing.tryAgain")}
        </Button>
      </div>
    );
  }
  return (
    <div className="flex flex-col gap-4 px-5 py-4" data-claw-pairing="waiting">
      <div className="flex flex-col gap-1">
        <p className="text-ui-15 font-semibold">{t("claw.settings.pairing.title")}</p>
        <p className="text-ui-13 text-muted-foreground">{t("claw.settings.pairing.intro", { name })}</p>
      </div>
      <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
        <ol className="flex min-w-0 flex-1 flex-col gap-3 text-ui-14">
          <li className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <span>1. {t("claw.settings.pairing.step1", { bot })}</span>
            {pairing.deep_link ? (
              <Button
                size="sm"
                variant="primary"
                onClick={() => openLink(pairing.deep_link as string)}
              >
                <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4" />
                {t("claw.settings.pairing.openInTelegram")}
              </Button>
            ) : null}
          </li>
          <li>2. {t("claw.settings.pairing.step2")}</li>
          <li className="flex flex-col gap-1.5">
            <span className="flex flex-wrap items-center gap-2 text-ui-13 text-muted-foreground">
              {t("claw.settings.pairing.fallback")}
              <code className="rounded-md bg-muted px-2 py-0.5 font-mono text-ui-14">{message}</code>
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label={t("claw.settings.pairing.copy")}
                title={copied ? t("claw.settings.pairing.copied") : t("claw.settings.pairing.copy")}
                onClick={() => {
                  void navigator.clipboard?.writeText(message).then(() => {
                    setCopied(true);
                    window.setTimeout(() => setCopied(false), 1500);
                  });
                }}
              >
                <HugeiconsIcon
                  icon={copied ? CheckmarkCircle02Icon : Copy01Icon}
                  strokeWidth={1.75}
                  className="size-4"
                />
              </Button>
            </span>
          </li>
        </ol>
        {pairing.deep_link ? (
          <div className="flex shrink-0 flex-col items-center gap-1.5 self-center">
            <div className="rounded-xl bg-white p-2.5">
              <QRCode value={pairing.deep_link} size={112} />
            </div>
            <span className="text-ui-11 text-muted-foreground">{t("claw.settings.pairing.qr")}</span>
          </div>
        ) : null}
      </div>
      <div className="flex items-center justify-between gap-3 border-t border-border/60 pt-3 text-ui-13 text-muted-foreground">
        <span className="flex items-center gap-2">
          <Spinner className="size-3.5" />
          {t("claw.settings.pairing.waiting", { time: countdown(pairing.expires_at, now) })}
        </span>
        <Button
          size="sm"
          variant="ghost"
          onClick={() => {
            void cancelTelegramPairing().then(() => refreshClawStatus());
          }}
        >
          {t("claw.settings.pairing.cancel")}
        </Button>
      </div>
    </div>
  );
}

/** The bot token (write-only), the paired account, and whether Telegram is used. */
export function TelegramSection({
  settings,
  save,
}: {
  settings: ClawSettings;
  save: (patch: DeepPartial<ClawSettings>) => Promise<boolean>;
}): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const telegram = status?.channels.telegram;
  const [token, setToken] = useState("");
  const [editing, setEditing] = useState(false);
  const [checking, setChecking] = useState(false);
  const [tokenError, setTokenError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<"unpair" | "remove" | null>(null);
  const pairing = telegram?.pairing ?? null;
  const pairingShown = pairing && pairing.state !== "none" && pairing.state !== "cancelled";

  const pair = async () => {
    try {
      useClawStore.setState((store) =>
        store.status
          ? {
              status: {
                ...store.status,
                channels: { telegram: { ...store.status.channels.telegram, pairing: null } },
              },
            }
          : {},
      );
      await startTelegramPairing();
      await refreshClawStatus();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    }
  };
  const saveToken = async () => {
    setChecking(true);
    setTokenError(null);
    try {
      const { bot_username } = await setTelegramToken(token.trim());
      setToken("");
      setEditing(false);
      toast.success(t("claw.settings.telegram.tokenSaved", { bot: bot_username }));
      const status = await refreshClawStatus();
      if (status && !status.channels.telegram.paired) await pair();
    } catch (error) {
      setTokenError(error instanceof Error ? error.message : String(error));
    } finally {
      setChecking(false);
    }
  };
  if (!telegram) return <></>;
  const name = status?.name || t("claw.defaultName");
  const showTokenField = !telegram.token_from_env && (!telegram.token_set || editing);
  const waiting = pairing?.state === "waiting" || pairing?.state === "saving";
  return (
    <SettingsSection title={t("claw.settings.telegram.label")} anchor="telegram">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 pt-3.5 pb-1">
        <p className="min-w-0 flex-[1_1_16rem] text-ui-13 leading-snug text-muted-foreground">
          {t("claw.settings.telegram.intro", { name })}
        </p>
        <Button size="sm" variant="ghost" onClick={() => openLink("https://t.me/BotFather")}>
          <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4" />
          {t("claw.settings.telegram.openBotFather")}
        </Button>
      </div>
      <SettingsRow
        label={t("claw.settings.telegram.token")}
        description={
          showTokenField ? (
            tokenError ? (
              <span className="text-destructive" data-claw-token-error="">{tokenError}</span>
            ) : (
              t("claw.settings.telegram.tokenHint")
            )
          ) : undefined
        }
      >
        {telegram.token_from_env ? (
          <span className="text-ui-15 text-muted-foreground">
            {t("claw.settings.telegram.tokenFromEnv", { variable: "UNSLOTH_CLAW_TELEGRAM_TOKEN" })}
          </span>
        ) : showTokenField ? (
          <form
            className="flex w-full max-w-md items-center gap-2 sm:w-auto"
            onSubmit={(event) => {
              event.preventDefault();
              if (token.trim()) void saveToken();
            }}
          >
            <Input
              type="password"
              autoComplete="off"
              value={token}
              onChange={(event) => setToken(event.target.value)}
              className="h-9 min-w-0 flex-1 rounded-full sm:w-72"
              aria-label={t("claw.settings.telegram.token")}
              data-claw-token=""
            />
            <Button type="submit" size="sm" variant="primary" disabled={!token.trim() || checking}>
              {checking ? <Spinner className="size-3.5" /> : null}
              {checking ? t("claw.settings.telegram.saving") : t("claw.settings.telegram.save")}
            </Button>
            {editing ? (
              <Button
                type="button"
                size="sm"
                variant="ghost"
                onClick={() => {
                  setEditing(false);
                  setToken("");
                  setTokenError(null);
                }}
              >
                {t("claw.settings.telegram.cancel")}
              </Button>
            ) : null}
          </form>
        ) : (
          <span className="flex flex-wrap items-center gap-2 text-ui-15 text-muted-foreground">
            <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4 text-[#229ED9]" />
            {telegram.bot_username ? `@${telegram.bot_username}` : t("claw.settings.telegram.tokenSet")}
            {/* Unpaired, the bot is only read for the pairing code: the row below says so. */}
            {telegram.paired && status?.running ? (
              <span
                className={telegram.connected ? "text-emerald-600 dark:text-emerald-400" : "text-destructive"}
                title={telegram.connected ? undefined : (telegram.last_error ?? undefined)}
              >
                {"· "}
                {telegram.connected
                  ? t("claw.settings.telegram.connected")
                  : telegram.last_error
                    ? `${t("claw.settings.telegram.notConnected")}: ${telegram.last_error}`
                    : t("claw.settings.telegram.notConnected")}
              </span>
            ) : null}
            <Button size="sm" variant="ghost" onClick={() => setEditing(true)}>
              {t("claw.settings.telegram.change")}
            </Button>
          </span>
        )}
      </SettingsRow>
      {telegram.token_set ? (
        <SettingsRow
          label={
            telegram.paired
              ? t("claw.settings.telegram.pairedWith", { id: String(telegram.owner_user_id ?? "") })
              : t("claw.settings.telegram.notPaired", { name })
          }
        >
          {waiting ? null : (
            <span className="flex items-center gap-1">
              <Button size="sm" variant="outline" onClick={() => void pair()}>
                {telegram.paired ? t("claw.settings.telegram.pairAgain") : t("claw.settings.telegram.pair")}
              </Button>
              {telegram.paired ? (
                <Button size="sm" variant="ghost" onClick={() => setConfirm("unpair")}>
                  {t("claw.settings.telegram.unpair")}
                </Button>
              ) : null}
            </span>
          )}
        </SettingsRow>
      ) : null}
      {pairingShown ? <TelegramPairingCard pairing={pairing} onRetry={() => void pair()} /> : null}
      {telegram.token_set && telegram.paired ? (
        <>
          <SettingsRow
            label={t("claw.settings.telegram.enabled")}
            description={t("claw.settings.telegram.enabledHint", { name })}
          >
            <Switch
              checked={settings.telegram.enabled}
              onCheckedChange={(checked) => void save({ telegram: { enabled: checked } })}
              aria-label={t("claw.settings.telegram.enabled")}
            />
          </SettingsRow>
          <SettingsRow
            label={t("claw.settings.telegram.notify")}
            description={t("claw.settings.telegram.notifyHint")}
          >
            <Switch
              checked={settings.notify.telegram}
              onCheckedChange={(checked) => void save({ notify: { telegram: checked } })}
              aria-label={t("claw.settings.telegram.notify")}
            />
          </SettingsRow>
        </>
      ) : null}
      {telegram.token_set && !telegram.token_from_env ? (
        <SettingsRow label={t("claw.settings.telegram.removeBotLabel", { name })}>
          <Button size="sm" variant="destructive" onClick={() => setConfirm("remove")}>
            {t("claw.settings.telegram.removeBot")}
          </Button>
        </SettingsRow>
      ) : null}
      <Confirm
        open={confirm !== null}
        onOpenChange={(open) => (open ? undefined : setConfirm(null))}
        title={
          confirm === "remove"
            ? t("claw.settings.telegram.removeBotConfirm")
            : t("claw.settings.telegram.unpairConfirm")
        }
        body={
          confirm === "remove"
            ? t("claw.settings.telegram.removeBotBody", { name })
            : t("claw.settings.telegram.unpairBody", { name })
        }
        confirmLabel={
          confirm === "remove" ? t("claw.settings.telegram.removeBot") : t("claw.settings.telegram.unpair")
        }
        onConfirm={() => {
          const action = confirm === "remove" ? removeTelegramToken() : unpairTelegram();
          setConfirm(null);
          void action.then(() => refreshClawStatus(), (error: unknown) => toast.error(String(error)));
        }}
      />
    </SettingsSection>
  );
}
