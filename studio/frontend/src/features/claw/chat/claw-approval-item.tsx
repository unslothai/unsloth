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
import { useNow } from "../use-now";
import { elapsedLabel } from "./claw-state";
import { useClawView } from "./use-claw-view";

function settledLabel(approval: ClawApproval, t: ReturnType<typeof useT>): string {
  if (approval.outcome === "allowed" || approval.outcome === "denied") {
    const verb = approval.outcome === "allowed" ? "allowed" : "denied";
    const where = approval.by === "telegram" ? "Telegram" : "Unsloth";
    return t(`claw.approvals.settled.${verb}${where}` as TranslationKey);
  }
  return t(`claw.approvals.settled.${approval.outcome ?? "cancelled"}` as TranslationKey);
}

function ActionIcon({ id }: { id: string }): ReactElement {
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

/** One activity row: icon tile, title, a status line and the action's text, then Allow and Deny. */
export function ApprovalItem({ approval }: { approval: ClawApproval }): ReactElement {
  const t = useT();
  const { openConversation } = useClawView();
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
  return (
    <div className="flex gap-3 py-3.5" data-claw-approval={approval.key}>
      <span className="flex size-10 shrink-0 items-center justify-center rounded-xl bg-muted text-foreground/80">
        <ActionIcon id={action.id} />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <span className="truncate text-ui-14 font-medium text-foreground">
          {t(`claw.approvals.action.${action.id}`, action.values)}
        </span>
        <span className="truncate text-ui-12 text-muted-foreground">
          {settled ? (
            settledLabel(approval, t)
          ) : (
            <span className="text-amber-600 tabular-nums dark:text-amber-400" title={t("claw.approvals.expiresHint")}>
              {t("claw.approvals.expiresIn", {
                time: elapsedLabel(now, Math.max(now, approval.expires_at)),
              })}
            </span>
          )}
          {" · "}
          {t(`claw.approvals.origin.${origin.id}`, origin.values)}
        </span>
        <code
          className={cn(
            "whitespace-pre-wrap break-all font-mono text-ui-12 leading-relaxed text-muted-foreground",
            open ? "max-h-72 overflow-y-auto rounded-xl bg-muted/60 px-3 py-2" : "line-clamp-2",
          )}
          title={open ? undefined : approval.summary}
          data-claw-approval-detail={open ? "open" : "closed"}
        >
          {open ? whole : approval.summary}
        </code>
        {open && approval.detail_cut ? (
          <span className="text-ui-12 text-destructive">{t("claw.approvals.detailCut")}</span>
        ) : null}
        {approval.detail || whole.includes("\n") || whole.length > 80 ? (
          <button
            type="button"
            aria-expanded={open}
            onClick={() => setOpen((shown) => !shown)}
            className="w-fit cursor-pointer text-ui-12 font-medium text-foreground underline-offset-2 hover:underline"
          >
            {open ? t("shell.navigation.showLess") : t("shell.navigation.showMore")}
          </button>
        ) : null}
        {approval.host_access ? (
          <span className="flex items-center gap-1.5 text-ui-12 text-destructive">
            <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-3.5" />
            {t("claw.approvals.hostAccess")}
          </span>
        ) : null}
        {settled ? null : (
          <div className="mt-1.5 flex items-center gap-1">
            <Button size="xs" variant="dark" className="rounded-full px-3" disabled={sending} onClick={() => void decide("allow")}>
              {t("claw.approvals.allow")}
            </Button>
            <Button size="xs" variant="ghost" className="rounded-full text-muted-foreground" disabled={sending} onClick={() => void decide("deny")}>
              {t("claw.approvals.deny")}
            </Button>
            {approval.thread_id && approval.origin === "chat" ? (
              <Button
                size="xs"
                variant="ghost"
                className="ml-auto rounded-full text-muted-foreground"
                onClick={() => openConversation(null)}
              >
                {t("claw.approvals.showInThread")}
              </Button>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
}
