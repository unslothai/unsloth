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
import { cn } from "@/lib/utils";
import { decideClawApproval } from "../api";
import { useClawStore } from "../store";
import type { ClawApproval } from "../types";
import { useNow } from "../use-now";
import { elapsedLabel } from "./claw-state";
import { useClawView } from "./use-claw-view";

// One empty list: a selector that returns a fresh [] each call re-renders without end.
const NO_APPROVALS: ClawApproval[] = [];

/** "Chat", "Job gguf-watch", "Heartbeat", "Browser". */
function approvalOrigin(approval: ClawApproval, t: ReturnType<typeof useT>): string {
  if (approval.kind === "browser") return t("claw.approvals.origin.browser");
  if (approval.origin.startsWith("job:")) {
    return t("claw.approvals.origin.job", { name: approval.origin.slice(4) });
  }
  if (approval.origin === "heartbeat") return t("claw.approvals.origin.heartbeat");
  return t("claw.approvals.origin.chat");
}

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
  return (
    <div className="flex flex-col gap-2 rounded-xl bg-muted/60 p-3" data-claw-approval={approval.key}>
      <div className="flex items-center gap-2 text-ui-12 text-muted-foreground">
        <span className="font-medium text-foreground">{approvalOrigin(approval, t)}</span>
        <span>·</span>
        <span>{approval.kind === "browser" ? "browser" : approval.tool.replace(/^mcp__/, "MCP ")}</span>
        {!settled ? (
          <span className="ml-auto tabular-nums">
            {t("claw.approvals.expiresIn", {
              time: elapsedLabel(now, Math.max(now, approval.expires_at)),
            })}
          </span>
        ) : null}
      </div>
      <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-background px-2.5 py-2 font-mono text-ui-12">
        {approval.summary}
      </pre>
      {approval.host_access ? (
        <p className="flex items-center gap-1.5 text-ui-12 text-destructive">
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={2} className="size-3.5" />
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
          <Button size="sm" variant="primary" disabled={sending} onClick={() => void decide("allow")}>
            {t("claw.approvals.allow")}
          </Button>
          <Button size="sm" variant="destructive" disabled={sending} onClick={() => void decide("deny")}>
            {t("claw.approvals.deny")}
          </Button>
          {approval.thread_id && approval.origin === "chat" ? (
            <Button
              size="sm"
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

/** Every request waiting for the owner (job and browser ones too), from the header. */
export function ClawApprovalTray(): ReactElement | null {
  const t = useT();
  const approvals = useClawStore((state) => state.status?.approvals ?? NO_APPROVALS);
  const open = approvals.filter((approval) => approval.outcome === null);
  if (approvals.length === 0) return null;
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <Button
          variant="ghost"
          size="sm"
          className={cn(
            "gap-1.5",
            open.length > 0 ? "text-amber-700 dark:text-amber-400" : "text-muted-foreground",
          )}
          aria-label={t("claw.approvals.count", { count: open.length })}
          data-claw-approval-tray=""
        >
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={2} className="size-4" />
          {open.length > 0 ? <span className="tabular-nums">{open.length}</span> : null}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="flex w-96 max-w-[calc(100vw-2rem)] flex-col gap-2 rounded-[14px] p-3">
        <p className="px-1 text-ui-13 font-semibold">{t("claw.approvals.tray")}</p>
        {approvals.length === 0 ? (
          <p className="px-1 text-ui-13 text-muted-foreground">{t("claw.approvals.trayEmpty")}</p>
        ) : (
          approvals.map((approval) => <ApprovalItem key={approval.key} approval={approval} />)
        )}
      </PopoverContent>
    </Popover>
  );
}
