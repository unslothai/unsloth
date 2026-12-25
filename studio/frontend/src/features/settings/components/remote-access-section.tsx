// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { usePlatformStore } from "@/config/env";
import { useLoginMode } from "@/features/auth/account-session";
import {
  loadRemoteAccess,
  restartRemoteAccess,
  startRemoteAccess,
  stopRemoteAccess,
  updateRemoteAccessAllow,
  updateRemoteAccessAutoStart,
  updateRemoteAccessConfig,
} from "@/features/settings/api/remote-access";
import {
  type RemoteAccessAction,
  type RemoteAccessStatus,
  type TunnelMode,
  namedTunnelErrorMessage,
  remoteAccessAction,
  remoteAccessAutoStartDescription,
  remoteAccessAutoStartReadOnly,
  remoteAccessBlockMessage,
  remoteAccessErrorMessage,
  remoteAccessPollDelay,
  remoteAccessSelfStopPoll,
  remoteAccessStopDisconnectsOrigin,
} from "@/features/settings/api/remote-access-state";
import { isTauri } from "@/lib/api-base";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { QrCode01Icon, StopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useRef, useState } from "react";
import QRCode from "react-qr-code";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import { ChangePasswordDialog } from "./change-password-dialog";
import { NamedTunnelSettings } from "./named-tunnel-settings";
import { CompactRowsContext, SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";
import { UrlPill } from "./url-pill";

const NAMED_START_ERRORS = new Set([
  "named_tunnel_busy",
  "configuration_changed",
  "named_setup_required",
  "credentials_unreadable",
  "configuration_invalid",
]);

type RemoteAccessOperation =
  | "start"
  | "stop"
  | "restart"
  | "auto"
  | "allow"
  | "config"
  | "named";

const STATE_LABEL: Record<RemoteAccessStatus["state"], string> = {
  off: "Off",
  starting: "Starting",
  online: "Online",
  stopping: "Stopping",
  error: "Error",
};

const ACTION_LABEL: Record<RemoteAccessAction, string> = {
  start: "Start",
  retry: "Retry",
  stop: "Stop",
};

const OWNER_LABEL: Record<
  Exclude<RemoteAccessStatus["managedBy"], null>,
  string
> = {
  launch: "Launch managed",
  settings: "Settings managed",
  colab: "Colab managed",
};

function stateDotClass(state?: RemoteAccessStatus["state"]): string {
  if (state === "online") {
    return "bg-emerald-500";
  }
  if (state === "starting" || state === "stopping") {
    return "animate-pulse bg-blue-500";
  }
  return state === "error" ? "bg-red-500" : "bg-muted-foreground";
}

function AccessStatus({
  status,
  inline = false,
}: {
  status: RemoteAccessStatus | null;
  inline?: boolean;
}) {
  const owner = status?.managedBy ? OWNER_LABEL[status.managedBy] : null;
  return (
    <output
      className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground"
      aria-live="polite"
    >
      <span
        className={cn(
          "size-2 rounded-full",
          // Beside the inline title the heading font sets its caps high: lift the dot onto their centre.
          inline && "relative -top-[0.0625em]",
          stateDotClass(status?.state),
        )}
      />
      {status ? STATE_LABEL[status.state] : "Unavailable"}
      {owner ? ` · ${owner}` : ""}
    </output>
  );
}

function RemoteUrlQrButton({ url }: { url: string }) {
  return (
    <Dialog>
      <DialogTrigger asChild={true}>
        <Button type="button" size="sm" variant="outline" className="gap-1.5">
          <HugeiconsIcon icon={QrCode01Icon} className="size-3.5" />
          QR
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-xs">
        <DialogHeader>
          <DialogTitle>Open on your phone</DialogTitle>
          <DialogDescription>
            Scan to open the remote URL in your phone’s browser.
          </DialogDescription>
        </DialogHeader>
        <div className="mx-auto mt-2 rounded-lg bg-white p-3">
          <QRCode value={url} size={192} />
        </div>
        <code className="block break-all text-center font-mono text-xs text-muted-foreground">
          {url}
        </code>
      </DialogContent>
    </Dialog>
  );
}

function StatusMessage({
  message,
  destructive,
}: {
  message?: string | null;
  destructive?: boolean;
}) {
  if (!message) {
    return null;
  }
  return (
    <p
      className={cn(
        "py-1.5 text-xs leading-snug",
        destructive ? "text-destructive" : "text-muted-foreground",
      )}
    >
      {message}
    </p>
  );
}

function RemoteUrlPanel({
  status,
  busy,
  onAllow,
  compact,
  highlight = false,
}: {
  status: RemoteAccessStatus | null;
  busy: boolean;
  onAllow: (allow: { tools?: boolean; mcp?: boolean }) => void;
  compact: boolean;
  highlight?: boolean;
}) {
  const t = useT();
  if (!status?.url) {
    return null;
  }
  return (
    <CompactRowsContext.Provider value={compact}>
      <div className="flex flex-col pb-1">
        {highlight ? (
          <span className="pt-2 text-sm font-medium text-foreground">
            New remote URL
          </span>
        ) : null}
        <UrlPill url={status.url} />
        <SettingsRow
          label={t("settings.remoteLan.allowToolCalls")}
          description="Let tool calls run while this URL is on. They can run code on this computer."
        >
          <Switch
            checked={status.allowTools}
            disabled={busy}
            onCheckedChange={(tools) => onAllow({ tools })}
            aria-label={t("settings.remoteLan.allowToolCalls")}
          />
        </SettingsRow>
        <SettingsRow
          label="Allow MCP"
          description="Let MCP servers that run local commands work while this URL is on."
        >
          <Switch
            checked={status.allowMcp}
            disabled={busy}
            onCheckedChange={(mcp) => onAllow({ mcp })}
            aria-label="Allow MCP"
          />
        </SettingsRow>
      </div>
    </CompactRowsContext.Provider>
  );
}

// The desktop owner uses a local secret, so this password is for remote browsers only.
function RemotePasswordRow({
  status,
  onDone,
}: {
  status: RemoteAccessStatus | null;
  onDone: () => void;
}) {
  const multi = useLoginMode() === "multi";
  if (!(isTauri && status)) {
    return null;
  }
  return (
    <SettingsRow
      label="Remote password"
      description={
        multi
          ? "This changes the installation owner's password. Every other account signs in with its own."
          : "Remote browsers sign in as unsloth. The Unsloth Desktop App keeps signing in automatically."
      }
    >
      <ChangePasswordDialog initial={status.passwordPending} onDone={onDone} />
    </SettingsRow>
  );
}

// `title`: the API screens show this same control as "Global HTTPS".
export function RemoteAccessSection({
  title = "Remote access",
  inline = false,
}: { title?: string; inline?: boolean } = {}) {
  const t = useT();
  const [status, setStatus] = useState<RemoteAccessStatus | null>(null);
  const [busy, setBusy] = useState<RemoteAccessOperation | null>(null);
  const [pollRevision, setPollRevision] = useState(0);
  const [pollEnabled, setPollEnabled] = useState(true);
  const [requestError, setRequestError] = useState<string | null>(null);
  const mutationEpoch = useRef(0);
  const pollSuppressed = useRef(false);
  const selfStopDisconnectExpected = useRef(false);
  const [restartedUrl, setRestartedUrl] = useState<string | null>(null);

  const applyStatus = useCallback((next: RemoteAccessStatus) => {
    setStatus(next);
    usePlatformStore.setState({
      cloudflareUrl: next.url,
      toolCallsPaused: next.toolCallsPaused,
    });
  }, []);

  // A password change rotates credentials, so drop in-flight polls and re-read.
  const refreshStatus = useCallback(() => {
    mutationEpoch.current += 1;
    setPollEnabled(true);
    setPollRevision((revision) => revision + 1);
  }, []);

  // biome-ignore lint/correctness/useExhaustiveDependencies: pollRevision intentionally restarts polling after a mutation
  useEffect(() => {
    if (!pollEnabled) {
      return;
    }
    let stopped = false;
    let timer: number | null = null;
    const schedule = (next: RemoteAccessStatus | null) => {
      if (!stopped && !pollSuppressed.current) {
        timer = window.setTimeout(poll, remoteAccessPollDelay(next));
      }
    };
    const poll = () => {
      if (pollSuppressed.current) {
        return;
      }
      if (document.hidden) {
        schedule(null);
        return;
      }
      const epoch = mutationEpoch.current;
      loadRemoteAccess()
        .then((next) => {
          if (
            !stopped &&
            !pollSuppressed.current &&
            mutationEpoch.current === epoch
          ) {
            const settled = remoteAccessSelfStopPoll(
              next,
              selfStopDisconnectExpected.current,
            );
            selfStopDisconnectExpected.current = settled.expectingDisconnect;
            if (settled.apply) {
              applyStatus(next);
            }
          }
          schedule(next);
        })
        .catch(() => {
          if (mutationEpoch.current !== epoch) {
            return;
          }
          if (selfStopDisconnectExpected.current) {
            setPollEnabled(false);
            return;
          }
          schedule(null);
        });
    };
    poll();
    return () => {
      stopped = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [applyStatus, pollEnabled, pollRevision]);

  const perform = async (
    operation: RemoteAccessOperation,
    request: () => Promise<RemoteAccessStatus>,
    pausePollingAfterSuccess = false,
  ) => {
    if (pollSuppressed.current) {
      return false;
    }
    mutationEpoch.current += 1;
    pollSuppressed.current = true;
    setBusy(operation);
    setRequestError(null);
    let originRetired = false;
    try {
      const next = await request();
      applyStatus(next);
      if (pausePollingAfterSuccess) {
        selfStopDisconnectExpected.current = true;
        originRetired = operation === "restart" && next.url !== status?.url;
      }
      return true;
    } catch (error) {
      // Other actions reconcile their errors through the next status poll.
      if (
        operation === "config" ||
        operation === "named" ||
        (operation === "start" && status?.mode === "named")
      ) {
        setRequestError(
          namedTunnelErrorMessage(
            error instanceof Error ? error.message : "",
            t,
          ),
        );
      }
      return false;
    } finally {
      setBusy(null);
      pollSuppressed.current = false;
      // A tunnel stop latches polling off; any later action means the origin is reachable.
      setPollEnabled(!originRetired);
      setPollRevision((revision) => revision + 1);
    }
  };

  const start = () => perform("start", startRemoteAccess);
  const disconnectsThisOrigin = remoteAccessStopDisconnectsOrigin(
    status?.url ?? null,
    typeof window === "undefined" ? "" : window.location.origin,
  );
  const stop = () => perform("stop", stopRemoteAccess, disconnectsThisOrigin);
  const restart = () =>
    perform(
      "restart",
      async () => {
        const next = await restartRemoteAccess();
        setRestartedUrl(next.url);
        return next;
      },
      disconnectsThisOrigin,
    );
  const setAutoStart = (enabled: boolean) =>
    perform("auto", () => updateRemoteAccessAutoStart(enabled));
  const setAllow = (allow: { tools?: boolean; mcp?: boolean }) =>
    perform("allow", () => updateRemoteAccessAllow(allow));

  const blockMessage = remoteAccessBlockMessage(
    status?.blockReason ?? null,
    isTauri,
  );
  const primaryAction = remoteAccessAction(status);
  const stopAction = primaryAction === "stop";
  const actionDisabled =
    busy !== null || (stopAction ? !status?.canStop : !status?.canStart);
  const actionLabel =
    busy === "start"
      ? "Starting…"
      : busy === "stop"
        ? "Stopping…"
        : ACTION_LABEL[primaryAction];

  const action = (
    <Button
      type="button"
      size="sm"
      variant={stopAction ? "outline" : "dark"}
      className="gap-1.5"
      onClick={stopAction ? stop : start}
      disabled={actionDisabled}
    >
      {stopAction ? (
        <HugeiconsIcon icon={StopIcon} className="size-3.5 fill-current" />
      ) : null}
      {actionLabel}
      {stopAction ? null : (
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          strokeWidth={2}
          // Trims the glyph's ~5px side bearing.
          className="-mx-1 size-3.5"
        />
      )}
    </Button>
  );
  // The QR sits beside the one button, so the URL below needs no heading of its own.
  const actions = (
    <div className="flex items-center gap-2">
      {status?.url ? <RemoteUrlQrButton url={status.url} /> : null}
      {status?.state === "online" && status.mode === "quick" ? (
        <Button
          type="button"
          size="sm"
          variant="outline"
          onClick={restart}
          disabled={actionDisabled || Boolean(status?.blockReason)}
        >
          {busy === "restart" ? "Restarting…" : "Restart"}
        </Button>
      ) : null}
      {action}
    </div>
  );
  const messages = (
    <>
      <StatusMessage
        message={
          requestError ??
          (status?.error && NAMED_START_ERRORS.has(status.error)
            ? namedTunnelErrorMessage(status.error, t)
            : remoteAccessErrorMessage(status?.error)) ??
          // The setup hint belongs with the domain controls on Remote & LAN.
          (status?.configurationError &&
          !(
            status.configurationError === "named_setup_required" &&
            (inline || !status.named.configuration)
          )
            ? namedTunnelErrorMessage(status.configurationError, t)
            : null)
        }
        destructive={true}
      />
      <StatusMessage message={blockMessage} />
      <RemoteUrlPanel
        status={status}
        busy={busy !== null}
        onAllow={setAllow}
        compact={inline}
        highlight={status?.url != null && status.url === restartedUrl}
      />
    </>
  );

  // The API screens: title, state and the one button on a single line. The password and
  // Start automatically stay on Remote & LAN.
  if (inline) {
    const needsSetup =
      !stopAction &&
      status?.configurationError === "named_setup_required" &&
      !status.blockReason;
    return (
      <section data-settings-label={title} className="flex flex-col">
        <div className="flex items-center justify-between gap-x-4 gap-y-2 py-2.5">
          <h2 className="settings-heading flex min-w-0 items-center gap-2 text-base font-semibold font-heading">
            {title}
            <AccessStatus status={status} inline={true} />
          </h2>
          {needsSetup ? (
            <Button
              type="button"
              size="sm"
              variant="dark"
              disabled={busy !== null}
              onClick={() =>
                useSettingsDialogStore.getState().openDialog("remote-lan")
              }
            >
              {t("settings.namedTunnel.setup")}
            </Button>
          ) : (
            actions
          )}
        </div>
        {messages}
      </section>
    );
  }

  return (
    <SettingsSection title={title} badge={<AccessStatus status={status} />}>
      <SettingsRow
        label="Cloudflare URL"
        description={t(
          status?.mode === "named"
            ? "settings.namedTunnel.namedDescription"
            : "settings.namedTunnel.quickDescription",
        )}
      >
        {actions}
      </SettingsRow>

      {messages}

      <SettingsRow label={t("settings.namedTunnel.mode")}>
        <Select
          value={status?.mode ?? "quick"}
          disabled={busy !== null || !status?.canConfigure}
          onValueChange={(mode) =>
            void perform("config", () =>
              updateRemoteAccessConfig({ mode: mode as TunnelMode }),
            )
          }
        >
          <SelectTrigger
            className="w-52 max-w-full"
            aria-label={t("settings.namedTunnel.mode")}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="quick">
              {t("settings.namedTunnel.quick")}
            </SelectItem>
            <SelectItem value="named">
              {t("settings.namedTunnel.named")}
            </SelectItem>
          </SelectContent>
        </Select>
      </SettingsRow>
      <RemotePasswordRow status={status} onDone={refreshStatus} />

      <SettingsRow
        label="Start automatically"
        description={remoteAccessAutoStartDescription(status, t)}
      >
        <Switch
          checked={status?.autoStart ?? false}
          disabled={busy !== null || remoteAccessAutoStartReadOnly(status)}
          onCheckedChange={setAutoStart}
          aria-label="Start automatically"
        />
      </SettingsRow>
      {status?.mode === "named" ? (
        <NamedTunnelSettings
          status={status}
          busy={busy !== null}
          perform={(request) => perform("named", request)}
        />
      ) : null}
    </SettingsSection>
  );
}
