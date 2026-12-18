// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { type TranslationKey, useT } from "@/i18n";
import { decideClawApproval } from "../api";
import { approvalAction, approvalOrigin } from "../approval-text";
import { useClawStore } from "../store";
import type { ClawApproval } from "../types";
import { useNow } from "../use-now";
import { elapsedLabel } from "./claw-state";
import { useClawView } from "./use-claw-view";

// One empty list: a selector that returns a fresh [] each call re-renders without end.
const NO_APPROVALS: ClawApproval[] = [];

/** "Allowed on Telegram" and the like, for an answer given elsewhere. */
function settledLabel(approval: ClawApproval, t: ReturnType<typeof useT>): string {
  if (approval.outcome === "allowed" || approval.outcome === "denied") {
    const verb = approval.outcome === "allowed" ? "allowed" : "denied";
    const where = approval.by === "telegram" ? "Telegram" : "Studio";
    return t(`claw.approvals.settled.${verb}${where}` as TranslationKey);
  }
  return t(`claw.approvals.settled.${approval.outcome ?? "cancelled"}` as TranslationKey);
}

export function ApprovalItem({ approval }: { approval: ClawApproval }): ReactElement {
  const t = useT();
  const { openConversation } = useClawView();
  const [sending, setSending] = useState(false);
  const now = useNow(1000);
  const decide = async (decision: "allow" | "deny") => {
    setSending(true);
    try {
      const { result } = await decideClawApproval(approval.key, decision);
      if (result === "stale") toast.info(t("claw.approvals.stale"));
    } catch (error) {
      toast.error(t("claw.approvals.failed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setSending(false);
    }
  };
  const settled = approval.outcome !== null;
  const origin = approvalOrigin(approval);
  const action = approvalAction(approval);
  return (
    <div className="flex flex-col gap-2 rounded-md bg-muted/70 p-3" data-claw-approval={approval.key}>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-ui-12 text-muted-foreground">
        <span className="font-medium text-foreground">
          {t(`claw.approvals.action.${action.id}`, action.values)}
        </span>
        <span>·</span>
        <span>{t(`claw.approvals.origin.${origin.id}`, origin.values)}</span>
        {!settled ? (
          <span className="ml-auto tabular-nums" title={t("claw.approvals.expiresHint")}>
            {t("claw.approvals.expiresIn", {
              time: elapsedLabel(now, Math.max(now, approval.expires_at)),
            })}
          </span>
        ) : null}
      </div>
      <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-words rounded-sm bg-background px-3 py-2 font-mono text-ui-12">
        {approval.summary}
      </pre>
      {approval.host_access ? (
        <p className="flex items-center gap-1.5 text-ui-12 text-destructive">
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-3.5" />
          {t("claw.approvals.hostAccess")}
        </p>
      ) : null}
      {settled ? (
        <p className="flex items-center gap-1.5 text-ui-13 text-muted-foreground">
          <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-4" />
          {settledLabel(approval, t)}
        </p>
      ) : (
        <div className="flex items-center gap-2">
          <Button size="xs" variant="dark" disabled={sending} onClick={() => void decide("allow")}>
            {t("claw.approvals.allow")}
          </Button>
          <Button size="xs" variant="ghost" className="text-muted-foreground" disabled={sending} onClick={() => void decide("deny")}>
            {t("claw.approvals.deny")}
          </Button>
          {approval.thread_id && approval.origin === "chat" ? (
            <Button
              size="xs"
              variant="ghost"
              className="ml-auto text-muted-foreground"
              onClick={() => openConversation(null)}
            >
              {t("claw.approvals.showInThread")}
            </Button>
          ) : null}
        </div>
      )}
    </div>
  );
}

/** Every request waiting for the owner (job and browser ones too), from the header. Shown only
 * while something waits: a settled request is told in its card in the conversation. */
export function ClawApprovalTray({ compact = false }: { compact?: boolean }): ReactElement | null {
  const t = useT();
  const approvals = useClawStore((state) => state.status?.approvals ?? NO_APPROVALS);
  const open = approvals.filter((approval) => approval.outcome === null);
  if (open.length === 0) return null;
  const label =
    open.length === 1
      ? t("claw.approvals.trayButtonOne")
      : t("claw.approvals.trayButton", { count: open.length });
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <Button
          variant="ghost"
          size="sm"
          className="gap-1.5 rounded-[10px] text-amber-700 aria-expanded:bg-nav-surface-hover dark:text-amber-400"
          aria-label={label}
          title={label}
          data-claw-approval-tray=""
        >
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-icon" />
          <span className="tabular-nums">{compact ? open.length : label}</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="menu-soft-surface flex w-96 max-w-[calc(100vw-2rem)] flex-col gap-2 rounded-lg border-0 p-3 ring-0">
        <p className="px-1 pb-0.5 text-ui-13 font-normal text-muted-foreground">{t("claw.approvals.tray")}</p>
        {open.map((approval) => (
          <ApprovalItem key={approval.key} approval={approval} />
        ))}
      </PopoverContent>
    </Popover>
  );
}
