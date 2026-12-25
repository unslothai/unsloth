// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  UnmeasuredCollapsible as Collapsible,
  UnmeasuredCollapsibleContent as CollapsibleContent,
  UnmeasuredCollapsibleTrigger as CollapsibleTrigger,
  CLOSE_FALLBACK_MARGIN_MS,
} from "@/components/ui/unmeasured-collapsible";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
// eslint-disable-next-line no-restricted-imports -- the feature barrel imports this component
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { useDetachThreadFromBottom } from "@/components/assistant-ui/use-intent-aware-autoscroll";
import { useCollapseScrollLock } from "@/hooks/use-collapse-scroll-lock";
import {
  autoMatchedMcpTools,
  formatMcpToolName,
  mcpServerFromProvenance,
  mcpToolFromProvenance,
  splitMcpToolName,
} from "@/features/chat/utils/mcp-tool-name";
import { McpAppFrame } from "@/features/chat/mcp-apps/mcp-app-frame";
import {
  type McpUiToolResult,
  isMcpUiToolResult,
} from "@/features/chat/mcp-apps/mcp-ui";
import { mcpSignInRequired } from "@/features/chat/mcp-sign-in-required";
import { useConnectorsDeepLink } from "@/features/connectors";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import {
  SANDBOX_FILE_TOOLS,
  type SandboxFile,
  folderSession,
  isSandboxToolResult,
  sandboxSessionIdFor,
} from "@/components/assistant-ui/sandbox-files";
import { withoutRagSources } from "@/components/assistant-ui/citation-utils";
import { SandboxFiles } from "@/components/assistant-ui/sandbox-files-view";
import { viewsPictureBelowCard } from "@/components/assistant-ui/tool-pictures";
import { useMessageMemo } from "@/components/assistant-ui/use-message-memo";
import { openImageViewer } from "@/components/image-viewer";
// eslint-disable-next-line no-restricted-imports -- not exported by the feature barrel
import { withTypeExtension } from "@/features/browser/download-safety";
import { useChatProjectScope } from "@/features/chat/chat-project-scope";
// eslint-disable-next-line no-restricted-imports -- the feature barrel imports this component
import { useToolAwaitingApproval } from "@/features/chat/tool-approval";
import { urlToBlob } from "@/lib/native-files";
import { stripAnsi, stringifyToolResult } from "@/lib/strip-ansi";
import { cn } from "@/lib/utils";
import {
  type ToolCallMessagePartComponent,
  type ToolCallMessagePartStatus,
  useAuiState,
} from "@assistant-ui/react";
import {
  COMPUTER_USE_TOOL,
  computerCallFullySaid,
  computerCallWhy,
  describeComputerCall,
  plainComputerResult,
} from "@/features/computer-use/summary";
import { Edit03Icon, Alert02Icon, CancelCircleIcon, Cursor02Icon } from "@hugeicons/core-free-icons";
import { LoaderIcon } from "lucide-react";
import { InternetGlyph } from "@/lib/internet-icon";
import { WrenchIcon } from "@/lib/wrench-icon";
import {
  type CSSProperties,
  type ComponentProps,
  type ElementType,
  memo,
  useCallback,
  useRef,
  useState,
} from "react";
import {
  approvalOutcomeOf,
  isToolCallCancelled,
  isToolCallRunning,
  plainBrowserResult,
  toolArgText,
  toolFallbackLabel,
} from "./tool-arg-text";
import {
  carryIntentOver,
  forgetToolIntent,
  recallToolIntent,
  rememberToolIntent,
  syncToolActivityPreference,
  toolActivityOpen,
  type ToolActivityPreferenceState,
} from "./tool-activity-open-state";

const ANIMATION_DURATION = 200;

export type ToolFallbackRootProps = Omit<
  ComponentProps<typeof Collapsible>,
  "open" | "onOpenChange"
> & {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  defaultOpen?: boolean;
  /** Stable identity of the card's tool work; a change here (regenerate/retry/restore)
   *  drops hand-set open state, activity flips do not. */
  intentKey?: string;
  /** Pins the card open above `open` and the collapse preference while awaiting a decision. */
  awaitingApproval?: boolean;
};

function ToolFallbackRoot({
  className,
  open: controlledOpen,
  onOpenChange: controlledOnOpenChange,
  defaultOpen = false,
  intentKey,
  awaitingApproval = false,
  children,
  ...props
}: ToolFallbackRootProps) {
  const collapsibleRef = useRef<HTMLDivElement>(null);
  const visibility = useChatPreferencesStore((state) => state.toolVisibility);
  const [uncontrolledState, setUncontrolledState] =
    useState<ToolActivityPreferenceState>(() => ({
      visibility,
      active: defaultOpen,
      override: recallToolIntent(intentKey) as boolean | null,
      intentKey,
    }));
  const syncedUncontrolledState = syncToolActivityPreference(
    uncontrolledState,
    visibility,
    defaultOpen,
    intentKey,
  );
  if (syncedUncontrolledState !== uncontrolledState) {
    if (
      uncontrolledState.override !== null &&
      syncedUncontrolledState.override === null
    ) {
      // Forget the PREVIOUS work's entry: the new key must keep whatever it has.
      forgetToolIntent(uncontrolledState.intentKey);
    } else if (uncontrolledState.intentKey !== intentKey) {
      // Same work, new identity (generation suffix landed): carry the intent over.
      carryIntentOver(uncontrolledState.intentKey, intentKey);
    }
    setUncontrolledState(syncedUncontrolledState);
  }
  const lockScroll = useCollapseScrollLock(collapsibleRef, ANIMATION_DURATION + CLOSE_FALLBACK_MARGIN_MS);

  const isControlled = controlledOpen !== undefined;
  const isOpen =
    awaitingApproval ||
    (isControlled ? controlledOpen : toolActivityOpen(syncedUncontrolledState));

  // Opening by hand grows the card downward; see the same note in reasoning.tsx.
  const detachFromBottom = useDetachThreadFromBottom();
  const messageRunning = useAuiState(
    ({ message }) => message.status?.type === "running",
  );
  const handleOpenChange = useCallback(
    (open: boolean) => {
      if (!open) {
        lockScroll();
      } else if (!messageRunning) {
        detachFromBottom();
      }
      if (!isControlled) {
        setUncontrolledState({ ...syncedUncontrolledState, override: open });
        rememberToolIntent(intentKey, open);
      }
      controlledOnOpenChange?.(open);
    },
    [
      syncedUncontrolledState,
      lockScroll,
      isControlled,
      controlledOnOpenChange,
      detachFromBottom,
      messageRunning,
    ],
  );

  return (
    <Collapsible
      ref={collapsibleRef}
      data-slot="tool-fallback-root"
      open={isOpen}
      onOpenChange={handleOpenChange}
      className={cn(
        "aui-tool-fallback-root group/tool-fallback-root w-full",
        className,
      )}
      style={
        {
          "--animation-duration": `${ANIMATION_DURATION}ms`,
        } as CSSProperties
      }
      {...props}
    >
      {children}
    </Collapsible>
  );
}

type ToolStatus = ToolCallMessagePartStatus["type"];

function EditGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} {...props} />;
}

// Not a tick: "Used tool" already says it finished.
function completeToolIcon(name: string): ElementType {
  if (name === COMPUTER_USE_TOOL) return ComputerGlyph;
  if (name === "edit_file") return EditGlyph;
  return name.startsWith("browser_") ? InternetGlyph : WrenchGlyph;
}

function ComputerGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={Cursor02Icon} strokeWidth={2} {...props} />;
}

// Stroke 2 like InternetGlyph beside it.
function WrenchGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={WrenchIcon} strokeWidth={2} {...props} />;
}

function CancelCircleGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={CancelCircleIcon} {...props} />;
}

function AlertCircleGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={Alert02Icon} {...props} />;
}

const statusIconMap: Record<Exclude<ToolStatus, "complete">, ElementType> = {
  running: LoaderIcon,
  incomplete: CancelCircleGlyph,
  "requires-action": AlertCircleGlyph,
};

function ToolFallbackTrigger({
  toolName,
  mcpServer,
  mcpTool,
  unapprovedName,
  status,
  icon: ToolIcon,
  singleLine = false,
  autoMatched,
  detail,
  suffix,
  className,
  ...props
}: ComponentProps<typeof CollapsibleTrigger> & {
  detail?: string;
  autoMatched?: string | null;
  /** Muted text after the name, e.g. a background task's state. */
  suffix?: string;
  // Relayed verbatim from provider SSE, so a non-string name lands here; formatMcpToolName needs a string.
  toolName: unknown;
  mcpServer?: string;
  mcpTool?: string;
  unapprovedName?: string;
  status?: ToolCallMessagePartStatus;
  icon?: ElementType;
  /** Keep the label to one line when open, for a label that repeats an argument the content shows in full. */
  singleLine?: boolean;
}) {
  const wrapWhenOpen = !singleLine;
  const statusType = status?.type ?? "complete";
  const isRunning = isToolCallRunning(status);
  const approvalOutcome = useAuiState(({ part }) => approvalOutcomeOf(part));
  const isCancelled =
    isToolCallCancelled(status) ||
    approvalOutcome === "cancelled" ||
    approvalOutcome === "connection_changed";
  const label = autoMatched ? "Unsloth found tools" : toolFallbackLabel(status, approvalOutcome);
  const name = toolArgText(toolName);
  const StatusIcon =
    statusType === "complete"
      ? completeToolIcon(name)
      : statusIconMap[statusType];
  const displayName =
    approvalOutcome && unapprovedName
      ? unapprovedName
      : name === COMPUTER_USE_TOOL
        ? `Computer use${detail ? ` · ${detail}` : ""}`
        : (autoMatched ?? formatMcpToolName(name, mcpServer, mcpTool) ?? name);

  return (
    <CollapsibleTrigger
      data-slot="tool-fallback-trigger"
      className={cn(
        // Brightens on hover like the Thinking trigger. The icon inherits this; the label
        // sets its own colour and picks it up through the group below.
        "aui-tool-fallback-trigger group/trigger flex w-full cursor-pointer items-center gap-2 text-trace-foreground text-sm transition-colors hover:text-foreground",
        className,
      )}
      {...props}
    >
      {isRunning ? (
        <Spinner className="aui-tool-fallback-trigger-icon" />
      ) : ToolIcon ? (
        <ToolIcon
          data-slot="tool-fallback-trigger-icon"
          className="aui-tool-fallback-trigger-icon size-4 shrink-0"
        />
      ) : (
        <StatusIcon
          data-slot="tool-fallback-trigger-icon"
          className="aui-tool-fallback-trigger-icon size-4 shrink-0"
        />
      )}
      <span
        data-slot="tool-fallback-trigger-label"
        className={cn(
          "aui-tool-fallback-trigger-label-wrapper relative min-w-0 text-left leading-none text-trace-foreground transition-colors",
          // A cancelled row stays muted: the strikethrough is the point, not the name.
          isCancelled ? "line-through" : "group-hover/trigger:text-foreground",
        )}
      >
        <span
          className={cn(
            "block truncate leading-normal",
            wrapWhenOpen &&
              "group-data-[state=open]/trigger:overflow-visible group-data-[state=open]/trigger:whitespace-normal group-data-[state=open]/trigger:break-words",
          )}
        >
          {label}:{" "}
          <span className="font-medium">{displayName}</span>
          {suffix ? (
            <span
              data-slot="tool-fallback-trigger-suffix"
              className="text-muted-foreground"
            >
              {" "}
              · {suffix}
            </span>
          ) : null}
        </span>
        {isRunning && (
          <span
            aria-hidden={true}
            data-slot="tool-fallback-trigger-shimmer"
            className={cn(
              "aui-tool-fallback-trigger-shimmer shimmer pointer-events-none absolute inset-0 block truncate leading-normal motion-reduce:animate-none",
              wrapWhenOpen &&
              "group-data-[state=open]/trigger:overflow-visible group-data-[state=open]/trigger:whitespace-normal group-data-[state=open]/trigger:break-words",
            )}
          >
            {label}:{" "}
            <span className="font-medium">{displayName}</span>
          </span>
        )}
      </span>
      <HugeiconsIcon
        icon={ChevronDownStandardIcon}
        data-slot="tool-fallback-trigger-chevron"
        className={cn(
          "aui-tool-fallback-trigger-chevron mr-1 size-3.5 shrink-0 self-center",
          "transition-[transform,opacity] duration-(--animation-duration) ease-out",
          "group-data-[state=closed]/trigger:-rotate-90",
          "group-data-[state=open]/trigger:rotate-0",
        )}
      />
    </CollapsibleTrigger>
  );
}

function ToolFallbackContent({
  className,
  children,
  ...props
}: ComponentProps<typeof CollapsibleContent>) {
  return (
    <CollapsibleContent
      data-slot="tool-fallback-content"
      closeDurationMs={ANIMATION_DURATION}
      className={cn(
        "aui-tool-fallback-content relative overflow-hidden text-trace-foreground text-sm outline-none",
        "group/collapsible-content ease-out",
        "data-[state=closed]:pointer-events-none",
        "duration-(--animation-duration)",
        className,
      )}
      {...props}
    >
      <div className="mt-2 flex flex-col gap-2 pl-5">{children}</div>
    </CollapsibleContent>
  );
}

function ToolFallbackArgs({
  argsText,
  className,
  ...props
}: ComponentProps<"div"> & {
  argsText?: string;
}) {
  if (!argsText) {
    return null;
  }

  return (
    <div
      data-slot="tool-fallback-args"
      className={cn("aui-tool-fallback-args", className)}
      {...props}
    >
      <pre className="aui-tool-fallback-args-value whitespace-pre-wrap text-xs">
        {argsText}
      </pre>
    </div>
  );
}

interface McpImageResult {
  text: string;
  images: { data: string; mimeType: string }[];
}

function isMcpImageResult(val: unknown): val is McpImageResult {
  if (typeof val !== "object" || val === null) {
    return false;
  }
  const v = val as { text?: unknown; images?: unknown };
  return (
    typeof v.text === "string" &&
    Array.isArray(v.images) &&
    v.images.length > 0 &&
    v.images.every(
      (img: unknown) =>
        typeof img === "object" &&
        img !== null &&
        typeof (img as { data?: unknown }).data === "string" &&
        typeof (img as { mimeType?: unknown }).mimeType === "string" &&
        // An imported chat can claim any type; the viewer must not offer a program or page for download.
        /^image\//i.test((img as { mimeType: string }).mimeType),
    )
  );
}

/** Outside ToolFallbackContent so it stays on screen with the card collapsed. */
function ToolFallbackMcpApp({
  toolName,
  result,
  argsText,
}: {
  toolName: string;
  result: McpUiToolResult;
  argsText?: string;
}) {
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  // The provider's project (the store's lags a thread switch): the adapter keys the run's session on it.
  const projectId = useChatProjectScope();
  const parts = splitMcpToolName(toolName);
  if (!parts) return null;
  return (
    <McpAppFrame
      serverId={parts.serverId}
      toolName={parts.tool}
      ui={result.ui}
      argsText={argsText}
      resultImages={result.images}
      threadId={threadId}
      sessionId={sandboxSessionIdFor(threadId, projectId)}
    />
  );
}

/** Outside ToolFallbackContent, like the widget: the way back in shows with the card collapsed. */
function ToolFallbackMcpSignIn({
  serverId,
  name,
  message,
}: {
  serverId: string;
  name?: string;
  message: string;
}) {
  const t = useT();
  return (
    <div
      data-slot="tool-fallback-mcp-sign-in"
      className="mt-2 ml-5 flex w-fit max-w-full items-center gap-3 rounded-lg border border-border px-3 py-2"
    >
      <div className="min-w-0 flex-1">
        <p className="truncate font-medium text-sm">
          {name ?? t("settings.tabs.connectors")}
        </p>
        <p className="text-muted-foreground text-xs">{message}</p>
      </div>
      <Button
        type="button"
        size="xs"
        variant="primary"
        onClick={() => {
          useConnectorsDeepLink.setState({ serverId, signIn: true });
          useSettingsDialogStore.getState().openDialog("connectors");
        }}
      >
        {t("settings.connectors.signIn")}
      </Button>
    </div>
  );
}

const toolImageSrc = (img: McpImageResult["images"][number]): string =>
  `data:${img.mimeType};base64,${img.data}`;

function ToolFallbackImages({
  images,
  className,
}: {
  images: McpImageResult["images"];
  className?: string;
}) {
  const t = useT();
  const open = (index: number) =>
    openImageViewer(
      images.map((img, i) => ({
        key: String(i),
        title: `Tool result ${i + 1}`,
        fileName: withTypeExtension(`tool-result-${i + 1}`, img.mimeType, true),
        load: () => urlToBlob(toolImageSrc(img)),
      })),
      index,
    );
  return (
    // items-start: a stretched flex child is enlarged to the full chat width.
    <div className={cn("flex flex-col items-start gap-2", className)}>
      {images.map((img, i) => (
        <button
          key={i}
          type="button"
          aria-label={t("library.viewer.openImageNamed", { prompt: `Tool result ${i + 1}` })}
          onClick={() => open(i)}
          className={cn(
            "max-w-full cursor-zoom-in rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
            // An SVG without a pixel width collapses to nothing in a shrink-wrapped button.
            /^image\/svg/i.test(img.mimeType) && "w-full",
          )}
        >
          <img
            src={toolImageSrc(img)}
            alt={`Tool result ${i + 1}`}
            loading="lazy"
            className="block h-auto max-h-[min(70dvh,620px)] max-w-full rounded-lg border border-border"
          />
        </button>
      ))}
    </div>
  );
}

function ToolFallbackResult({
  result,
  className,
  ...props
}: ComponentProps<"div"> & {
  result?: unknown;
}) {
  if (result === undefined) {
    return null;
  }

  const imageResult = isMcpImageResult(result) ? result : null;
  // Strip SGR escapes from colourised CLIs; a plain <pre> cannot style them.
  const resultText = imageResult ? null : stringifyToolResult(result);

  return (
    <div
      data-slot="tool-fallback-result"
      className={cn("aui-tool-fallback-result pt-2", className)}
      {...props}
    >
      <p className="aui-tool-fallback-result-header font-semibold">Result:</p>
      {imageResult ? (
        <>
          {imageResult.text && (
            <pre className="aui-tool-fallback-result-content whitespace-pre-wrap text-xs">
              {stripAnsi(imageResult.text)}
            </pre>
          )}
          <ToolFallbackImages images={imageResult.images} className="mt-2" />
        </>
      ) : (
        <pre className="aui-tool-fallback-result-content whitespace-pre-wrap text-xs">
          {resultText}
        </pre>
      )}
    </div>
  );
}

function ToolFallbackError({
  status,
  className,
  ...props
}: ComponentProps<"div"> & {
  status?: ToolCallMessagePartStatus;
}) {
  if (status?.type !== "incomplete") {
    return null;
  }

  const error = status.error;
  const errorText = error
    ? typeof error === "string"
      ? error
      : JSON.stringify(error)
    : null;

  if (!errorText) {
    return null;
  }

  const isCancelled = status.reason === "cancelled";
  const headerText = isCancelled ? "Cancelled reason:" : "Error:";

  return (
    <div
      data-slot="tool-fallback-error"
      className={cn("aui-tool-fallback-error", className)}
      {...props}
    >
      <p className="aui-tool-fallback-error-header font-semibold text-muted-foreground">
        {headerText}
      </p>
      <p className="aui-tool-fallback-error-reason text-muted-foreground">
        {errorText}
      </p>
    </div>
  );
}

const ToolFallbackImpl: ToolCallMessagePartComponent = ({
  toolCallId,
  toolName,
  argsText,
  result,
  status,
  ...rest
}) => {
  // Confirmation controls come from thread.tsx's `withToolConfirmation`; this stays presentational.
  const provenance = (rest as { provenance?: unknown }).provenance;
  // Stable identity of this card's tool work; changes only when the work is
  // replaced (regenerate/retry/restore), never when later calls append.
  const intentKey = useAuiState(
    ({ part, message }) =>
      part.type === "tool-call"
        ? `${message.id}:${part.toolCallId}:${(part as { generationToolCallId?: string }).generationToolCallId ?? ""}`
        : null,
  );
  const isCancelled = isToolCallCancelled(status);
  // A widget result's pane shows the text (and images) the model saw, never its UI seed.
  const widget = isMcpUiToolResult(result, toolName) ? result : null;
  // Show the receipt in the pane and any created files below it.
  const created =
    SANDBOX_FILE_TOOLS.has(toolName) && isSandboxToolResult(result)
      ? (result as typeof result & { files?: SandboxFile[] })
      : null;
  const shown = created
    ? created.text
    : widget?.images?.length
      ? { text: widget.text, images: widget.images }
      : toolName.startsWith("browser_")
        ? plainBrowserResult(result)
        : toolName === COMPUTER_USE_TOOL
          ? plainComputerResult(result)
          : toolName === "search_conversation"
            ? withoutRagSources(result)
            : (widget?.text ?? result);
  const computerSteps = toolName === COMPUTER_USE_TOOL ? describeComputerCall(argsText) : [];

  const originalShown = useMessageMemo(
    (message) => toolName === "view_image" && viewsPictureBelowCard(message.parts, toolCallId),
    [toolName, toolCallId],
  );
  const picture =
    !isCancelled &&
    !originalShown &&
    !widget &&
    (toolName === "view_image" || toolName.startsWith("mcp__")) &&
    isMcpImageResult(shown)
      ? shown
      : null;

  const signIn =
    isCancelled || isToolCallRunning(status)
      ? null
      : mcpSignInRequired(toolName, result);

  // Open while it waits on Allow / Deny, so what is being approved is readable.
  const awaitingApproval = useToolAwaitingApproval(toolCallId);

  return (
    <ToolFallbackRoot
      data-chat-tool-call={toolCallId}
      defaultOpen={isToolCallRunning(status)}
      awaitingApproval={awaitingApproval}
      intentKey={intentKey ?? undefined}
    >
      <ToolFallbackTrigger
        toolName={toolName}
        mcpServer={mcpServerFromProvenance(provenance)}
        mcpTool={mcpToolFromProvenance(provenance)}
        autoMatched={autoMatchedMcpTools(provenance, result)}
        status={status}
        detail={
          computerSteps.length > 0
            ? // The model's word for it once it runs; the steps themselves while it asks.
              (!awaitingApproval && computerCallWhy(argsText)) || computerSteps.join(", ")
            : undefined
        }
        singleLine={computerSteps.length > 0}
      />
      {!isCancelled && widget && (
        <ToolFallbackMcpApp
          toolName={toolName}
          result={widget}
          argsText={argsText}
        />
      )}
      {signIn && (
        <ToolFallbackMcpSignIn
          serverId={signIn.serverId}
          name={mcpServerFromProvenance(provenance)}
          message={signIn.message}
        />
      )}
      <ToolFallbackContent>
        <ToolFallbackError status={status} />
        <ToolFallbackArgs
          argsText={
            computerSteps.length > 0
              ? // With the call as sent beneath them when the steps do not say all of it.
                computerSteps.join("\n") + (computerCallFullySaid(argsText) ? "" : `\n\n${argsText}`)
              : argsText
          }
          className={cn(isCancelled && "opacity-60")}
        />
        {!isCancelled && <ToolFallbackResult result={picture ? picture.text : shown} />}
      </ToolFallbackContent>
      {picture && <ToolFallbackImages className="ml-5 mt-2" images={picture.images} />}
      {/* Files stay outside even when the card is collapsed (#10425) */}
      {created && (
        <SandboxFiles
          className="ml-5"
          sessionId={folderSession(created)}
          files={created.files ?? []}
        />
      )}
    </ToolFallbackRoot>
  );
};

const ToolFallback = memo(
  ToolFallbackImpl,
) as unknown as ToolCallMessagePartComponent & {
  Root: typeof ToolFallbackRoot;
  Trigger: typeof ToolFallbackTrigger;
  Content: typeof ToolFallbackContent;
  Args: typeof ToolFallbackArgs;
  Result: typeof ToolFallbackResult;
  Error: typeof ToolFallbackError;
};

ToolFallback.displayName = "ToolFallback";
ToolFallback.Root = ToolFallbackRoot;
ToolFallback.Trigger = ToolFallbackTrigger;
ToolFallback.Content = ToolFallbackContent;
ToolFallback.Args = ToolFallbackArgs;
ToolFallback.Result = ToolFallbackResult;
ToolFallback.Error = ToolFallbackError;

export {
  ToolFallback,
  ToolFallbackRoot,
  ToolFallbackTrigger,
  ToolFallbackContent,
  ToolFallbackArgs,
  ToolFallbackResult,
  ToolFallbackError,
};
