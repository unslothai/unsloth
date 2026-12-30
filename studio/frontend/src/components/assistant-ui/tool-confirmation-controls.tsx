// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import {
  ApprovalActions,
  ApprovalCard,
  ApprovalDetails,
  ApprovalKey,
  ApprovalSentence,
  ApprovalWarning,
  swallowKey,
  useArmedApproval,
  useTypingInField,
} from "@/components/approval-card";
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
import { attachmentTextLanguage } from "@/features/chat/attachment-content";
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
import { mcpServerFromProvenance, mcpToolFromProvenance, splitMcpToolName } from "@/features/chat/utils/mcp-tool-name";
import { alwaysAllowMcpTool } from "@/features/chat/mcp-tool-permission";
import { alwaysAllowComputerUseApp } from "@/features/computer-use/store";
import { COMPUTER_USE_TOOL, alwaysAllowableApp } from "@/features/computer-use/summary";
import { type TranslationKey, useT } from "@/i18n";
import { hasHiddenText, isLookalikeHost, reviewInline, reviewText } from "@/lib/review-text";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import { InternetGlyph } from "@/lib/internet-icon";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { WrenchIcon } from "@/lib/wrench-icon";
import {
  ComputerTerminal01Icon,
  Cursor02Icon,
  Edit03Icon,
  Image01Icon,
} from "@hugeicons/core-free-icons";
import {
  COMPOSER_INPUT_SELECTOR,
  isSurfaceBackgrounded,
  useShortcut,
  useShortcutLabel,
} from "@/features/settings";
import type {
  ToolCallMessagePartComponent,
  ToolCallMessagePartStatus,
} from "@assistant-ui/react";
import { type ReactNode, useCallback, useEffect, useId, useRef, useState } from "react";
import { useChatActive, useChatNavigationStore } from "@/features/chat";
import { useChatShortcutClaims } from "@/features/chat/side-chat-focus";
import { type ApprovalRequest, approvalRequest } from "./approval-request";
import { CopyBtn, DownloadBtn } from "./tool-code-cell";

const hugeicon = (icon: typeof WrenchIcon) => <HugeiconsIcon icon={icon} strokeWidth={1.75} />;

const TOOL_LABELS: Record<string, string> = {
  terminal: "Terminal",
  python: "Python",
  edit_file: "edit_file",
  web_search: "web_search",
};

const KIND_CONTEXT: Record<ApprovalRequest["kind"], TranslationKey> = {
  terminal: "settings.sandbox.terminal",
  python: "settings.sandbox.python",
  edit: "approvalCard.where.edit",
  search: "approvalCard.where.search",
  open: "approvalCard.where.search",
  computer: "computerUse.label",
  tool: "approvalCard.where.tool",
};

const DOWNLOAD_NAMES: Record<string, string> = { bash: "command.sh", python: "script.py", html: "page.html" };

const ARIA_KEYS: Record<string, string> = { "↩": "Enter", Enter: "Enter", Esc: "Escape" };

const KIND_ICONS: Record<ApprovalRequest["kind"], () => ReactNode> = {
  terminal: () => hugeicon(ComputerTerminal01Icon),
  python: () => hugeicon(ComputerTerminal01Icon),
  edit: () => hugeicon(Edit03Icon),
  search: () => <InternetGlyph />,
  open: () => <InternetGlyph />,
  computer: () => hugeicon(Cursor02Icon),
  tool: () => hugeicon(WrenchIcon),
};

export function ToolConfirmationControls({
  toolCallId,
  toolName,
  args,
  argsText,
  mcpServer,
  mcpTool,
  result,
  status,
}: {
  toolCallId?: string;
  toolName: string;
  args?: unknown;
  argsText?: string;
  mcpServer?: string;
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
    fullAccessAllowed && confirmation && !confirmation.imageDisclosure && !confirmation.quoted && !confirmation.paidPicture &&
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
      s.alwaysAllowToolsBySession.get(autoAllowKey)?.get(toolName) === (confirmation?.mcpConnection ?? ""),
  );
  const t = useT();

  const scopeId = useId();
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
  const mcpName = splitMcpToolName(toolName);
  const serverName = mcpServer ?? mcpName?.serverId ?? "";
  const toolLabel = mcpTool ?? mcpName?.tool ?? TOOL_LABELS[toolName] ?? toolName;
  const request = approvalRequest(toolName, toolLabel, showControls ? args : null, showControls ? argsText : "");
  const hiddenText = [request.subject, request.details, request.rest].some(hasHiddenText);
  const downloadName = DOWNLOAD_NAMES[request.language ?? ""];
  // Enter may only allow what was in view, whole, for a moment.
  const [folded, setFolded] = useState(false);
  const [restFolded, setRestFolded] = useState(false);
  const enterAllowed = keyboardReady && !computerAsk?.risks.length && !hiddenText && !request.lookalike;
  const { armed, mayApprove } = useArmedApproval(
    cardRef,
    enterAllowed && !folded && !restFolded ? confirmation?.approvalId ?? null : null,
  );
  const typing = useTypingInField();
  const approveKey = useShortcutLabel("approveToolRequest");
  const denyKey = useShortcutLabel("declineToolRequest");
  const approveByKey = () => {
    if (mayApprove()) void resolve("allow");
  };
  const denyByKey = (event: KeyboardEvent) => {
    swallowKey(event);
    void resolve("deny");
  };
  useShortcut("approveToolRequest", approveByKey, {
    enabled: keyboardReady,
    claims: chatUncovered,
    skipInTextFields: true,
  });
  useShortcut("declineToolRequest", denyByKey, {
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
        ...sandboxPaths.read.map((path) => t("toolApproval.readOnly", { path: reviewText(path) })),
        ...sandboxPaths.write.map((path) => t("toolApproval.writable", { path: reviewText(path) })),
      ]
    : [];

  const offerAlways = !disclosure && !quoted && (!computer || !!alwaysApp);
  const offerFullAccess = !disclosure && !quoted && !paid && fullAccessAllowed && permissionMode !== "full" &&
    !!confirmation?.sessionId && !!confirmation?.runId;

  if (!showControls) return null;
  if (rememberedApproval === "pending" || ((autoAllowed || chatFullAccess) && !failed)) return null;

  const fullAccessMenu = offerFullAccess ? (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          size="sm"
          variant={offerAlways ? "outline" : "dark"}
          className="rounded-s-none px-1.5"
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

  const title = disclosure ? (
    <ApprovalSentence id="approvalCard.shareImage" values={{ server: disclosure.server }} />
  ) : paid ? (
    <ApprovalSentence id="approvalCard.paidPicture" values={{ provider: paid.provider }} />
  ) : (
    <ApprovalSentence
      id={`approvalCard.ask.${request.kind}` as TranslationKey}
      values={{ path: request.subject, query: request.subject, host: request.subject, tool: request.subject }}
    />
  );
  const scope: { id: TranslationKey; values?: Record<string, string> } = paid
    ? { id: "approvalCard.always.paid" }
    : alwaysApp
      ? { id: "approvalCard.always.computerApp", values: { app: alwaysApp } }
      : mcpName
        ? { id: "approvalCard.always.mcp", values: { tool: toolLabel } }
        : { id: "approvalCard.always.tool", values: { tool: toolLabel } };
  // One answer covers more than this call for these two.
  const allowLabel = disclosure
    ? t("approvalCard.shareOnce")
    : t(paid || computer ? "browser.agent.allow" : "approvalCard.allowOnce");

  return (
    <ApprovalCard
      cardRef={cardRef}
      data-replaces-details={true}
      icon={mcpName ? hugeicon(ConnectorPlugIcon) : paid ? hugeicon(Image01Icon) : KIND_ICONS[request.kind]()}
      context={
        mcpName
          ? reviewInline(serverName)
          : request.kind === "open"
            ? reviewText(request.subject)
            : t(paid ? "approvalCard.where.picture" : KIND_CONTEXT[request.kind])
      }
      title={title}
      note={
        <ApprovalSentence
          id={mcpName ? "approvalCard.willCallFrom" : "approvalCard.willCall"}
          values={{ tool: mcpTool ?? mcpName?.tool ?? toolName, server: serverName }}
        />
      }
    >
      {request.details ? (
        <ApprovalDetails
          text={request.details}
          language={request.diff ? attachmentTextLanguage(request.subject, null) : request.language}
          diff={request.diff}
          actions={
            downloadName ? (
              <>
                <CopyBtn text={request.details} />
                <DownloadBtn code={request.details} name={downloadName} />
              </>
            ) : null
          }
          onFolded={setFolded}
        />
      ) : null}
      {request.rest ? (
        <ApprovalDetails
          label={request.details || request.subject ? t("approvalCard.otherOptions") : undefined}
          text={request.rest}
          language="json"
          onFolded={setRestFolded}
        />
      ) : null}
      {disclosure ? (
        <ApprovalWarning data-slot="image-disclosure">
          <ApprovalSentence
            id="approvalCard.shareImageNote"
            values={{
              server: disclosure.server,
              tool: disclosure.tool,
              host: disclosure.destination,
            }}
            own={{ size: formatBytes(disclosure.size_bytes) }}
          />
        </ApprovalWarning>
      ) : null}
      {paid ? (
        <ApprovalWarning data-slot="paid-picture-ask">
          {t("paidPicture.ask", { model: reviewInline(paid.model), provider: reviewInline(paid.provider), count: paid.limit })}
        </ApprovalWarning>
      ) : null}
      {computer && !disclosure ? (
        <ApprovalWarning data-slot="computer-use-ask">
          {computerReasons.length > 0
            ? t("computerUse.approval.because", { reasons: reviewText(computerReasons.join("; ")) })
            : t("computerUse.approval.note")}
        </ApprovalWarning>
      ) : null}
      {quoted ? (
        <ApprovalWarning data-slot="quoted-call">{t("toolApproval.quoted")}</ApprovalWarning>
      ) : null}
      {sandboxPaths ? (
        <ApprovalWarning data-slot="sandbox-paths">
          {sandboxGrants.length > 0
            ? t("toolApproval.sandboxed", { paths: sandboxGrants.join(", ") })
            : t("toolApproval.sandboxedNoPaths")}
        </ApprovalWarning>
      ) : null}
      {hiddenText ? <ApprovalWarning>{t("approvalCard.hiddenText")}</ApprovalWarning> : null}
      {request.lookalike ? <ApprovalWarning>{t("approvalCard.lookalike")}</ApprovalWarning> : null}
      <ApprovalActions>
        {offerAlways ? (
          <div className="me-auto inline-flex gap-px">
            <Button
              size="sm"
              variant="outline"
              className={fullAccessMenu ? "rounded-e-none" : undefined}
              aria-describedby={scopeId}
              disabled={pending !== null || failure === "gone"}
              onClick={() => void resolve("allow", !alwaysApp, false, alwaysApp ?? "")}
            >
              <span className="cap-centered">
                {alwaysApp ? t("computerUse.approval.alwaysAllowApp", { app: reviewInline(alwaysApp) }) : t("networkRequest.always")}
              </span>
            </Button>
            {fullAccessMenu}
          </div>
        ) : null}
        <div className="ms-auto flex flex-wrap items-center justify-end gap-2">
          <Button
            size="sm"
            variant="outline"
            aria-keyshortcuts={keyboardReady ? ARIA_KEYS[denyKey ?? ""] : undefined}
            disabled={pending !== null || failure === "gone"}
            onClick={() => void resolve("deny")}
          >
            <span className="cap-centered">{t("networkRequest.deny")}</span>
            {keyboardReady ? <ApprovalKey label={denyKey} live={true} /> : null}
          </Button>
          <div className="inline-flex gap-px">
            <Button
              size="sm"
              variant="dark"
              data-approve=""
              aria-keyshortcuts={enterAllowed && !folded && !restFolded ? ARIA_KEYS[approveKey ?? ""] : undefined}
              className={fullAccessMenu && !offerAlways ? "rounded-e-none" : undefined}
              title={enterAllowed && typing && approveKey ? t("approvalCard.keyHint", { key: approveKey }) : undefined}
              disabled={pending !== null || failure === "gone"}
              onClick={() => void resolve("allow")}
            >
              <span className="cap-centered">{allowLabel}</span>
              {enterAllowed ? <ApprovalKey label={approveKey} live={armed && !typing} filled={true} /> : null}
            </Button>
            {offerAlways ? null : fullAccessMenu}
          </div>
        </div>
      </ApprovalActions>
      {offerAlways ? (
        <p id={scopeId} className="text-ui-12 text-muted-foreground">
          <ApprovalSentence id={scope.id} values={scope.values} />
        </p>
      ) : null}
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
        <p role="alert" className="text-ui-12p5 text-destructive">
          {t(failure === "gone" ? "approvalCard.gone" : "networkRequest.failed")}
        </p>
      ) : null}
    </ApprovalCard>
  );
}

function NetworkRequestControls({ toolCallId }: { toolCallId?: string }) {
  const t = useT();
  const scopeId = useId();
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
    <ApprovalCard
      icon={<InternetGlyph />}
      context={reviewText(host)}
      title={
        <ApprovalSentence
          id={
            request.kind === "upload"
              ? "approvalCard.ask.upload"
              : request.tool === "web"
                ? "approvalCard.ask.open"
                : "approvalCard.ask.connect"
          }
          values={{ host }}
          own={{ tool }}
        />
      }
      note={request.kind === "upload" ? t("approvalCard.uploadNote", { size: formatBytes(request.sent) }) : null}
    >
      {isLookalikeHost(request.host) ? (
        <ApprovalWarning>{t("approvalCard.lookalike")}</ApprovalWarning>
      ) : null}
      <ApprovalActions>
        {request.canAlways ? (
          <Button
            size="sm"
            variant="outline"
            className="me-auto"
            aria-describedby={scopeId}
            disabled={pending}
            onClick={() => void answer("always")}
          >
            {t("networkRequest.always")}
          </Button>
        ) : null}
        <div className="ms-auto flex flex-wrap items-center justify-end gap-2">
          <Button size="sm" variant="outline" disabled={pending} onClick={() => void answer("deny")}>
            {t("networkRequest.deny")}
          </Button>
          <Button size="sm" variant="dark" disabled={pending} onClick={() => void answer("allow")}>
            {t("networkRequest.allow")}
          </Button>
        </div>
      </ApprovalActions>
      {request.canAlways ? (
        <p id={scopeId} className="text-ui-12 text-muted-foreground">
          <ApprovalSentence id="approvalCard.always.site" values={{ host: request.host }} />
        </p>
      ) : null}
      {failed ? (
        <p role="alert" className="text-ui-12p5 text-destructive">
          {t("networkRequest.failed")}
        </p>
      ) : null}
    </ApprovalCard>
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
        args={props.args}
        argsText={props.argsText}
        mcpServer={mcpServerFromProvenance((props as { provenance?: unknown }).provenance)}
        mcpTool={mcpToolFromProvenance((props as { provenance?: unknown }).provenance)}
        result={props.result}
        status={props.status}
      />
      <NetworkRequestControls toolCallId={props.toolCallId} />
    </>
  );
  return WithToolConfirmation;
}
