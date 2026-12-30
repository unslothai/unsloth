// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { Button } from "@/components/ui/button";
import { AlertDialog } from "@/components/ui/alert-dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { HugeiconsIcon } from "@hugeicons/react";
import { getAuthSessionEpoch } from "@/features/auth";
import { useFullAccessAllowed } from "@/features/auth/account-session";
import { formatBytes } from "@/features/hub";
import { FullAccessConfirmContent } from "@/features/chat/permission-mode-select";
import { hasChatFullAccess, withChatFullAccess } from "@/features/chat/utils/chat-full-access";
import { toolChoiceRevision } from "@/features/chat/utils/always-allow-storage";
import {
  resolveNetworkRequest,
  resolveToolConfirmation,
  ToolApprovalGoneError,
} from "@/features/chat/api/chat-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useCreateImageStore } from "@/features/chat/stores/create-image-store";
import { mcpToolFromProvenance } from "@/features/chat/utils/mcp-tool-name";
import { alwaysAllowMcpTool } from "@/features/chat/mcp-tool-permission";
import { alwaysAllowComputerUseApp } from "@/features/computer-use/store";
import { COMPUTER_USE_TOOL, alwaysAllowableApp } from "@/features/computer-use/summary";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import {
  COMPOSER_INPUT_SELECTOR,
  isSurfaceBackgrounded,
  useShortcut,
} from "@/features/settings";
import type {
  ToolCallMessagePartComponent,
  ToolCallMessagePartStatus,
} from "@assistant-ui/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useChatActive, useChatNavigationStore } from "@/features/chat";
import { useChatShortcutClaims } from "@/features/chat/side-chat-focus";

export function ToolConfirmationControls({
  toolCallId,
  toolName,
  mcpTool,
  result,
  status,
}: {
  toolCallId?: string;
  toolName: string;
  mcpTool?: string;
  result: unknown;
  status?: ToolCallMessagePartStatus;
}) {
  const confirmation = useChatRuntimeStore((s) =>
    toolCallId &&
    Object.prototype.hasOwnProperty.call(s.toolConfirmations, toolCallId)
      ? s.toolConfirmations[toolCallId]
      : undefined,
  );
  const fullAccessAllowed = useFullAccessAllowed();
  const permissionMode = useChatRuntimeStore((s) =>
    withChatFullAccess(s, s.chatFullAccessGrants, confirmation?.threadId).permissionMode,
  );
  const grantChatFullAccess = useChatRuntimeStore((s) => s.grantChatFullAccess);
  const chatFullAccess = useChatRuntimeStore((s) =>
    fullAccessAllowed && confirmation && !confirmation.imageDisclosure && !confirmation.quoted && !confirmation.paidPicture && !confirmation.toolRule &&
    hasChatFullAccess(s.chatFullAccessGrants, confirmation.threadId, confirmation.runId),
  );
  const allowToolAlways = useChatRuntimeStore((s) => s.allowToolAlways);
  const clearToolConfirmation = useChatRuntimeStore(
    (s) => s.clearToolConfirmation,
  );
  const autoAllowKey = confirmation?.autoAllowKey ?? "";
  const disclosure = confirmation?.imageDisclosure;
  const quoted = !!confirmation?.quoted;
  const paid = confirmation?.paidPicture;
  // A tool rule asks under Full access too and is never answered from memory.
  const toolRule = confirmation?.toolRule;
  // The server decides when a computer call asks, so only an app can be always allowed.
  const computer = toolName === COMPUTER_USE_TOOL;
  const computerAsk = computer ? confirmation?.computerUse : undefined;
  const alwaysApp = permissionMode === "ask" ? null : alwaysAllowableApp(computerAsk);
  const autoAllowed = useChatRuntimeStore(
    (s) =>
      !disclosure &&
      !quoted &&
      !paid &&
      !computer &&
      !toolRule &&
      s.alwaysAllowToolsBySession.get(autoAllowKey)?.get(toolName) === (confirmation?.mcpConnection ?? ""),
  );
  const t = useT();

  const [fullAccessOpen, setFullAccessOpen] = useState(false);
  const [decided, setDecided] = useState(false);
  const [manualPending, setPending] = useState<"allow" | "deny" | null>(null);
  const [manualFailure, setFailure] = useState<"retry" | "gone" | null>(null);
  const rememberedApproval = confirmation?.rememberedApproval;
  const pending = rememberedApproval === "pending" ? "allow" : manualPending;
  const failure = manualFailure ?? (
    pending === null && rememberedApproval !== "pending" ? rememberedApproval ?? null : null
  );
  const failed = failure !== null;

  // A reused card can hold another tool's approval until it redraws; that tool's Always allow must not answer it.
  const awaiting =
    confirmation !== undefined &&
    confirmation.toolName === toolName &&
    result === undefined &&
    status?.type === "running";
  const showControls = awaiting && !decided;

  const resolve = useCallback(
    async (decision: "allow" | "deny", alsoAlways = false, fullAccess = false, alwaysApp = "") => {
      if (!toolCallId || !confirmation) return;
      const epoch = getAuthSessionEpoch();
      const choiceVersion = useChatRuntimeStore.getState().chatPermissionChoiceVersion;
      const revision = alsoAlways && toolChoiceRevision();
      setPending(decision);
      setFailure(null);
      try {
        const ok = await resolveToolConfirmation(
          confirmation.sessionId,
          confirmation.approvalId,
          decision,
          fullAccess,
        );
        if (ok && getAuthSessionEpoch() === epoch) {
          const sameChoice = useChatRuntimeStore.getState().chatPermissionChoiceVersion === choiceVersion &&
            (!alsoAlways || revision === toolChoiceRevision());
          if (fullAccess && confirmation.runId && sameChoice) {
            // Autosave may adopt the first turn while the POST is in flight.
            const current = useChatRuntimeStore.getState().toolConfirmations[toolCallId];
            const target = current?.approvalId === confirmation.approvalId ? current : confirmation;
            grantChatFullAccess({
              runId: confirmation.runId,
              sessionId: confirmation.sessionId,
              threadId: target.threadId,
            });
          }
          // Only after the backend accepted, or a failed press auto-approves.
          if (alsoAlways && confirmation.paidPicture) {
            // The question about the bill, not this tool in this chat.
            useCreateImageStore.getState().setAskBeforePaid(false);
            alsoAlways = false;
          }
          if (alsoAlways && autoAllowKey && sameChoice) allowToolAlways(autoAllowKey, toolName, confirmation.mcpConnection);
          if (alsoAlways && sameChoice) void alwaysAllowMcpTool(toolName, mcpTool);
          if (alwaysApp) void alwaysAllowComputerUseApp(alwaysApp).catch(() => undefined);
          setDecided(true);
          clearToolConfirmation(toolCallId);
        } else {
          setFailure("retry");
        }
      } catch (err) {
        setFailure(err instanceof ToolApprovalGoneError ? "gone" : "retry");
      } finally {
        setPending(null);
      }
    },
    [
      toolCallId,
      confirmation,
      clearToolConfirmation,
      allowToolAlways,
      grantChatFullAccess,
      autoAllowKey,
      toolName,
      mcpTool,
    ],
  );

  useEffect(() => {
    if (showControls && (autoAllowed || chatFullAccess) && pending === null && !failed) {
      void resolve("allow", false, !!chatFullAccess);
    }
  }, [showControls, autoAllowed, chatFullAccess, pending, failed, resolve]);

  const chatActive = useChatActive();
  const cardRef = useRef<HTMLDivElement>(null);
  const claimsShortcut = useChatShortcutClaims(cardRef);
  const soleRequest = useChatRuntimeStore(
    (s) => Object.keys(s.toolConfirmations).length === 1,
  );
  // A sidebar selection handles Escape without consuming it; dismissing it must not deny.
  const selectionActive = useChatNavigationStore((s) => s.selectionActive);
  const keyboardReady =
    !disclosure &&
    !quoted &&
    !paid &&
    chatActive &&
    !fullAccessOpen &&
    soleRequest &&
    !selectionActive &&
    showControls &&
    pending === null &&
    !((autoAllowed || chatFullAccess) && !failed);
  // Under a dialog the chords must not answer a call the user cannot see.
  const chatUncovered = () =>
    claimsShortcut() && !isSurfaceBackgrounded(COMPOSER_INPUT_SELECTOR);
  useShortcut("approveToolRequest", () => void resolve("allow"), {
    enabled: keyboardReady,
    claims: chatUncovered,
    skipInTextFields: true,
  });
  useShortcut("declineToolRequest", () => void resolve("deny"), {
    enabled: keyboardReady,
    claims: chatUncovered,
    skipInTextFields: true,
    // Escape types nothing in the composer; Enter would send.
    textFieldException: COMPOSER_INPUT_SELECTOR,
  });

  const computerReasons = [
    ...(computerAsk?.risks ?? []),
    ...(computerAsk?.apps ?? []).map((app) => t("computerUse.approval.newApp", { app })),
  ];
  const sandboxPaths = disclosure || computer ? undefined : confirmation?.sandboxPaths;
  const sandboxGrants = sandboxPaths
    ? [
        ...sandboxPaths.read.map((path) => t("toolApproval.readOnly", { path })),
        ...sandboxPaths.write.map((path) => t("toolApproval.writable", { path })),
      ]
    : [];

  const offerAlways = !disclosure && !quoted && !toolRule && (!computer || !!alwaysApp);
  const offerFullAccess = !disclosure && !quoted && !paid && fullAccessAllowed && permissionMode !== "full" &&
    !!confirmation?.sessionId && !!confirmation?.runId;

  if (!showControls) return null;
  if (rememberedApproval === "pending" || ((autoAllowed || chatFullAccess) && !failed)) return null;

  const fullAccessMenu = offerFullAccess ? (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          size="xs"
          variant={offerAlways ? "outline" : "dark"}
          className="rounded-l-none px-1.5"
          aria-label="More ways to allow"
          disabled={pending !== null || failure === "gone"}
        >
          <HugeiconsIcon icon={ChevronDownStandardIcon} />
        </Button>
      </DropdownMenuTrigger>
      {/* The menu style forces --radius-lg, so the pill sets that. */}
      <DropdownMenuContent sideOffset={4} className="w-auto min-w-0 p-0.5 [--radius-lg:9999px]">
        <DropdownMenuItem
          variant="destructive"
          className="my-0 min-h-0 gap-1.5 rounded-full px-2.5 py-1 text-xs [&_svg:not([class*='size-'])]:size-3.5"
          disabled={pending !== null || failure === "gone"}
          onClick={() => setFullAccessOpen(true)}
        >
          <ShieldAlertGlyph />
          <span className="cap-centered">Full Access</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  ) : null;

  return (
    <div ref={cardRef} className="flex flex-wrap items-center gap-2 pt-1">
      {disclosure ? (
        <p className="w-full text-xs text-muted-foreground">
          Send your attached image ({formatBytes(disclosure.size_bytes)}) to{" "}
          {disclosure.server} ({disclosure.tool}) at {disclosure.destination}?
          The server may keep it.
        </p>
      ) : null}
      {paid ? (
        <p className="w-full text-xs text-muted-foreground" data-slot="paid-picture-ask">
          {t("paidPicture.ask", { model: paid.model, provider: paid.provider, count: paid.limit })}
        </p>
      ) : null}
      {computer && !disclosure ? (
        <p className="w-full text-xs text-muted-foreground" data-slot="computer-use-ask">
          {computerReasons.length > 0
            ? t("computerUse.approval.because", { reasons: computerReasons.join("; ") })
            : t("computerUse.approval.note")}
        </p>
      ) : null}
      {toolRule ? (
        <p className="w-full text-xs text-muted-foreground" data-slot="tool-rule-ask">
          {t("toolApproval.askedByRule", { name: toolRule })}
        </p>
      ) : null}
      {quoted ? (
        <p className="w-full text-xs text-muted-foreground" data-slot="quoted-call">
          {t("toolApproval.quoted")}
        </p>
      ) : null}
      {sandboxPaths ? (
        <p className="w-full text-xs text-muted-foreground" data-slot="sandbox-paths">
          {sandboxGrants.length > 0
            ? t("toolApproval.sandboxed", { paths: sandboxGrants.join(", ") })
            : t("toolApproval.sandboxedNoPaths")}
        </p>
      ) : null}
      <div className="inline-flex gap-px">
        <Button
          size="xs"
          variant="dark"
          className={fullAccessMenu && !offerAlways ? "rounded-r-none" : undefined}
          aria-keyshortcuts={disclosure || quoted || paid ? undefined : "Enter"}
          disabled={pending !== null || failure === "gone"}
          onClick={() => void resolve("allow")}
        >
          <span className="cap-centered">{disclosure ? "Share image once" : "Allow"}</span>
        </Button>
        {offerAlways ? null : fullAccessMenu}
      </div>
      {offerAlways ? (
        <div className="inline-flex gap-px">
          <Button
            size="xs"
            variant="outline"
            className={fullAccessMenu ? "rounded-r-none" : undefined}
            disabled={pending !== null || failure === "gone"}
            onClick={() => void resolve("allow", !alwaysApp, false, alwaysApp ?? "")}
          >
            <span className="cap-centered">
              {alwaysApp ? t("computerUse.approval.alwaysAllowApp", { app: alwaysApp }) : "Always allow"}
            </span>
          </Button>
          {fullAccessMenu}
        </div>
      ) : null}
      <Button
        size="xs"
        variant="ghost"
        className="text-muted-foreground"
        aria-keyshortcuts={disclosure || quoted || paid ? undefined : "Escape"}
        disabled={pending !== null || failure === "gone"}
        onClick={() => void resolve("deny")}
      >
        <span className="cap-centered">Deny</span>
      </Button>
      {offerFullAccess ? (
        <AlertDialog open={fullAccessOpen} onOpenChange={setFullAccessOpen}>
          <FullAccessConfirmContent
            onConfirm={() => {
              setFullAccessOpen(false);
              void resolve("allow", false, true);
            }}
            onClose={() => setFullAccessOpen(false)}
          />
        </AlertDialog>
      ) : null}
      {failure !== null ? (
        <span className="text-xs text-destructive">
          {failure === "gone"
            ? "This request is no longer waiting for an answer."
            : "Could not send your decision. Try again."}
        </span>
      ) : null}
    </div>
  );
}

function NetworkRequestControls({ toolCallId }: { toolCallId?: string }) {
  const t = useT();
  const request = useChatRuntimeStore((s) =>
    toolCallId && Object.prototype.hasOwnProperty.call(s.toolNetworkRequests, toolCallId)
      ? s.toolNetworkRequests[toolCallId]
      : undefined,
  );
  const setToolNetworkRequest = useChatRuntimeStore((s) => s.setToolNetworkRequest);
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);
  if (!toolCallId || !request) return null;

  const answer = async (decision: "allow" | "always" | "deny") => {
    setPending(true);
    setFailed(false);
    try {
      if (await resolveNetworkRequest(request.sessionId, request.id, decision, true)) {
        setToolNetworkRequest(toolCallId, null, request.id);
      } else {
        setFailed(true);
      }
    } catch (err) {
      if (err instanceof ToolApprovalGoneError) setToolNetworkRequest(toolCallId, null, request.id);
      else setFailed(true);
    } finally {
      setPending(false);
    }
  };

  const tool = request.tool === "terminal" ? "Terminal" : "Python";
  const host =
    request.port === 443 || request.port === 80 ? request.host : `${request.host}:${request.port}`;

  return (
    <div className="flex flex-wrap items-center gap-2 pt-1" data-slot="network-request">
      <p className="w-full text-xs text-muted-foreground">
        {request.kind === "upload"
          ? t("networkRequest.upload", { tool, host, size: formatBytes(request.sent) })
          : request.tool === "web"
            ? t("networkRequest.page", { host })
            : t("networkRequest.ask", { tool, host })}
      </p>
      <Button size="xs" disabled={pending} onClick={() => void answer("allow")}>
        {t("networkRequest.allow")}
      </Button>
      {request.canAlways ? (
        <Button size="xs" variant="outline" disabled={pending} onClick={() => void answer("always")}>
          {t("networkRequest.always")}
        </Button>
      ) : null}
      <Button size="xs" variant="destructive" disabled={pending} onClick={() => void answer("deny")}>
        {t("networkRequest.deny")}
      </Button>
      {failed ? <span className="text-xs text-destructive">{t("networkRequest.failed")}</span> : null}
    </div>
  );
}

export function withToolConfirmation(
  Component: ToolCallMessagePartComponent,
): ToolCallMessagePartComponent {
  const WithToolConfirmation: ToolCallMessagePartComponent = (props) => (
    <>
      <Component {...props} />
      <ToolConfirmationControls
        toolCallId={props.toolCallId}
        toolName={props.toolName}
        mcpTool={mcpToolFromProvenance((props as { provenance?: unknown }).provenance)}
        result={props.result}
        status={props.status}
      />
      <NetworkRequestControls toolCallId={props.toolCallId} />
    </>
  );
  return WithToolConfirmation;
}
