// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CodeIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { TerminalIcon } from "lucide-react";
import { type ReactElement, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { type TranslationKey, useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { FileGlyph } from "@/lib/file-icon";
import { InternetGlyph } from "@/lib/internet-icon";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { cn } from "@/lib/utils";
import { WrenchIcon } from "@/lib/wrench-icon";
import { decideClawApproval } from "../api";
import { approvalAction, approvalOrigin } from "../approval-text";
import type { ClawApproval } from "../types";
import { useClawStore } from "../store";
import { useNow } from "../use-now";
import { elapsedLabel } from "./claw-state";
import { useClawView } from "./use-claw-view";

function settledLabel(approval: ClawApproval, t: ReturnType<typeof useT>): string {
  if (approval.outcome === "allowed" || approval.outcome === "denied") {
    const verb = approval.outcome === "allowed" ? "allowed" : "denied";
    const where = approval.by === "telegram" ? "Telegram" : "Studio";
    return t(`claw.approvals.settled.${verb}${where}` as TranslationKey);
  }
  return t(`claw.approvals.settled.${approval.outcome ?? "cancelled"}` as TranslationKey);
}

export function ApprovalIcon({ id }: { id: string }): ReactElement {
  const className = "size-4.5";
  switch (id) {
    case "terminal":
      return <TerminalIcon className={className} strokeWidth={1.75} />;
    case "python":
      return <HugeiconsIcon icon={CodeIcon} strokeWidth={1.75} className={className} />;
    case "editFile":
      return <FileGlyph strokeWidth={1.75} className={className} />;
    case "webSearch":
      return <InternetGlyph strokeWidth={1.75} className={className} />;
    case "mcp":
      return <HugeiconsIcon icon={ConnectorPlugIcon} strokeWidth={1.75} className={className} />;
    case "browser":
      return <HugeiconsIcon icon={CursorInWindowIcon} strokeWidth={1.75} className={className} />;
    default:
      return <HugeiconsIcon icon={WrenchIcon} strokeWidth={1.75} className={className} />;
  }
}

export function ApprovalItem({ approval }: { approval: ClawApproval }): ReactElement {
  const t = useT();
  const { openConversation } = useClawView();
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const [sending, setSending] = useState(false);
  const [open, setOpen] = useState(false);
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
  const whole = approval.detail ?? approval.summary;
  const origin = approvalOrigin(approval);
  const action = approvalAction(approval);
  const from = t(`claw.approvals.origin.${origin.id}`, origin.values);
  return (
    <div className="flex flex-col gap-2.5 py-3 first:pt-1.5 last:pb-0" data-claw-approval={approval.key}>
      <div className="flex min-w-0 flex-col gap-0.5">
        <span className="flex min-w-0 items-center gap-2 text-ui-14 font-medium text-foreground">
          <ApprovalIcon id={action.id} />
          <span className="truncate">{t(`claw.approvals.action.${action.id}`, action.values)}</span>
        </span>
        <span className="truncate text-ui-12 text-muted-foreground">
          {approval.thread_id && approval.origin === "chat" ? (
            <button
              type="button"
              title={t("claw.approvals.showInThread")}
              onClick={() => openConversation(approval.thread_id === current ? null : approval.thread_id)}
              className="cursor-pointer underline-offset-2 hover:text-foreground hover:underline"
            >
              {from}
            </button>
          ) : (
            from
          )}
          {" · "}
          {settled ? (
            settledLabel(approval, t)
          ) : (
            <span className="tabular-nums" title={t("claw.approvals.expiresHint")}>
              {t("claw.approvals.expiresIn", {
                time: elapsedLabel(now, Math.max(now, approval.expires_at)),
              })}
            </span>
          )}
        </span>
      </div>
      <div className="rounded-xl bg-background/60 px-3 py-2">
        <code
          className={cn(
            "font-mono text-ui-12 leading-relaxed break-all whitespace-pre-wrap text-foreground/80",
            open ? "block max-h-72 overflow-y-auto" : "line-clamp-2",
          )}
          title={open ? undefined : approval.summary}
          data-claw-approval-detail={open ? "open" : "closed"}
        >
          {open ? whole : approval.summary}
        </code>
        {approval.detail || whole.includes("\n") || whole.length > 80 ? (
          <button
            type="button"
            aria-expanded={open}
            onClick={() => setOpen((shown) => !shown)}
            className="mt-1 cursor-pointer text-ui-12 text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
          >
            {open ? t("shell.navigation.showLess") : t("shell.navigation.showMore")}
          </button>
        ) : null}
      </div>
      {open && approval.detail_cut ? (
        <span className="text-ui-12 text-destructive">{t("claw.approvals.detailCut")}</span>
      ) : null}
      {approval.host_access ? (
        <span className="flex items-center gap-1.5 text-ui-12 text-destructive">
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-3.5" />
          {t("claw.approvals.hostAccess")}
        </span>
      ) : null}
      {settled ? null : (
        <div className="grid grid-cols-2 gap-2">
          <Button size="sm" variant="dark" className="rounded-full" disabled={sending} onClick={() => void decide("allow")}>
            {t("claw.approvals.allow")}
          </Button>
          <Button size="sm" variant="muted" className="rounded-full border-border dark:border-transparent" disabled={sending} onClick={() => void decide("deny")}>
            {t("claw.approvals.deny")}
          </Button>
        </div>
      )}
    </div>
  );
}
