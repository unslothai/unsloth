"use client";

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  memo,
  useCallback,
  useMemo,
  useRef,
  useState,
  type FC,
  type PropsWithChildren,
} from "react";
import { useAuiState } from "@assistant-ui/react";
import { useMessageMemo } from "@/components/assistant-ui/use-message-memo";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
// eslint-disable-next-line no-restricted-imports -- this file is in the startup cycle; the chat barrel closes it.
import { useReasoningRoundStore } from "@/features/chat/stores/reasoning-round-store";
import {
  endsFoldedSpan,
  governingReasoningEnd,
  reasoningRoundKey,
} from "./thinking-fold";
import {
  toolOutputKey,
  useToolPaneScope,
  useUnresolvedToolPaneScope,
} from "@/features/chat/tool-output-scope";
import { HugeiconsIcon } from "@hugeicons/react";
import { cva, type VariantProps } from "class-variance-authority";
import {
  UnmeasuredCollapsible as Collapsible,
  UnmeasuredCollapsibleContent as CollapsibleContent,
  UnmeasuredCollapsibleTrigger as CollapsibleTrigger,
  CLOSE_FALLBACK_MARGIN_MS,
} from "@/components/ui/unmeasured-collapsible";
import { useDetachThreadFromBottom } from "@/components/assistant-ui/use-intent-aware-autoscroll";
import { useCollapseScrollLock } from "@/hooks/use-collapse-scroll-lock";
import { cn } from "@/lib/utils";
import { Spinner } from "@/components/ui/spinner";
import { awaitsConfirmation, holdsOwnOutput } from "./tool-fold-exemptions";
import {
  carryIntentOver,
  forgetToolIntent,
  recallToolIntent,
  rememberToolIntent,
  syncToolActivityPreference,
  toolActivityOpen,
  type ToolActivityPreferenceState,
} from "./tool-activity-open-state";
// eslint-disable-next-line no-restricted-imports -- this file is in the startup cycle; the chat barrel closes it.
import { foldIsActive } from "@/features/chat/utils/display-visibility";
import { WrenchIcon } from "@/lib/wrench-icon";

const ANIMATION_DURATION = 200;

const toolGroupVariants = cva("aui-tool-group-root group/tool-group w-full", {
  variants: {
    variant: {
      outline: "corner-squircle rounded-xl border py-3",
      ghost: "",
      muted:
        "corner-squircle rounded-xl border border-muted-foreground/30 bg-muted/30 py-3",
    },
  },
  defaultVariants: { variant: "ghost" },
});

export type ToolGroupRootProps = Omit<
  React.ComponentProps<typeof Collapsible>,
  "open" | "onOpenChange"
> &
  VariantProps<typeof toolGroupVariants> & {
    open?: boolean;
    onOpenChange?: (open: boolean) => void;
    defaultOpen?: boolean;
    /** Stable identity of the group's tool work; a change here (regenerate/retry/restore)
     *  drops hand-set open state, activity flips do not. */
    intentKey?: string;
    /** True when a member card was hand-opened before this group mounted
     *  (card->group wrapping remounts the cards); inherited as the initial intent. */
    inheritOpen?: boolean;
  };

function ToolGroupRoot({
  className,
  variant,
  open: controlledOpen,
  onOpenChange: controlledOnOpenChange,
  defaultOpen = false,
  intentKey,
  inheritOpen = false,
  children,
  ...props
}: ToolGroupRootProps) {
  const collapsibleRef = useRef<HTMLDivElement>(null);
  // Without this sync, a hand-expanded group stays open while every card inside it closes.
  const visibility = useChatPreferencesStore((state) => state.toolVisibility);
  const [uncontrolledState, setUncontrolledState] =
    useState<ToolActivityPreferenceState>(() => ({
      visibility,
      active: defaultOpen,
      override:
        (recallToolIntent(intentKey) ??
          (inheritOpen ? true : null)) as boolean | null,
      intentKey,
    }));
  const syncedUncontrolledState = syncToolActivityPreference(
    uncontrolledState,
    visibility,
    defaultOpen,
    intentKey,
  );
  if (syncedUncontrolledState !== uncontrolledState) {
    // A replaced setting or work invalidates the hand-set intent: forget it too,
    // or a later remount would re-find the stale entry.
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
  const isOpen = isControlled
    ? controlledOpen
    : toolActivityOpen(syncedUncontrolledState);

  // Opening by hand grows the group downward; see the same note in reasoning.tsx.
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
      data-slot="tool-group-root"
      data-variant={variant ?? "ghost"}
      open={isOpen}
      onOpenChange={handleOpenChange}
      className={cn(
        toolGroupVariants({ variant }),
        "group/tool-group-root",
        className,
      )}
      style={
        {
          "--animation-duration": `${ANIMATION_DURATION}ms`,
        } as React.CSSProperties
      }
      {...props}
    >
      {children}
    </Collapsible>
  );
}

function ToolGroupTrigger({
  count,
  active = false,
  className,
  ...props
}: React.ComponentProps<typeof CollapsibleTrigger> & {
  count: number;
  active?: boolean;
}) {
  const label = `${count} tool ${count === 1 ? "call" : "calls"}`;

  return (
    <CollapsibleTrigger
      data-slot="tool-group-trigger"
      className={cn(
        // Muted like the tool rows it summarises, so only the answer is at full foreground.
        "aui-tool-group-trigger group/trigger flex w-full cursor-pointer items-center gap-2 text-trace-foreground text-sm transition-colors hover:text-foreground",
        "group-data-[variant=outline]/tool-group-root:px-4",
        "group-data-[variant=muted]/tool-group-root:px-4",
        "group-data-[variant=ghost]/tool-group-root:px-0",
        className,
      )}
      {...props}
    >
      {active ? (
        <Spinner className="aui-tool-group-trigger-loader" />
      ) : (
        <HugeiconsIcon
          icon={WrenchIcon}
          data-slot="tool-group-trigger-wrench"
          className="size-4 shrink-0 text-foreground"
          strokeWidth={2}
        />
      )}
      <span
        data-slot="tool-group-trigger-label"
        className={cn(
          "aui-tool-group-trigger-label-wrapper relative inline-block text-left font-medium leading-none",
        )}
      >
        <span>{label}</span>
        {active && (
          <span
            aria-hidden
            data-slot="tool-group-trigger-shimmer"
            className="aui-tool-group-trigger-shimmer shimmer pointer-events-none absolute inset-0 motion-reduce:animate-none"
          >
            {label}
          </span>
        )}
      </span>
      <HugeiconsIcon
        icon={ChevronDownStandardIcon}
        data-slot="tool-group-trigger-chevron"
        className={cn(
          "aui-tool-group-trigger-chevron size-3.5 shrink-0",
          "transition-transform duration-(--animation-duration) ease-out",
          "group-data-[state=closed]/trigger:-rotate-90",
          "group-data-[state=open]/trigger:rotate-0",
        )}
      />
    </CollapsibleTrigger>
  );
}

function ToolGroupContent({
  className,
  children,
  ...props
}: React.ComponentProps<typeof CollapsibleContent>) {
  return (
    <CollapsibleContent
      data-slot="tool-group-content"
      closeDurationMs={ANIMATION_DURATION}
      className={cn(
        "aui-tool-group-content relative overflow-hidden text-sm outline-none",
        "group/collapsible-content ease-out",
        "data-[state=closed]:pointer-events-none",
        "duration-(--animation-duration)",
        className,
      )}
      {...props}
    >
      <div
        className={cn(
          "mt-2 flex flex-col gap-2",
          "group-data-[variant=outline]/tool-group-root:mt-3 group-data-[variant=outline]/tool-group-root:border-t group-data-[variant=outline]/tool-group-root:px-4 group-data-[variant=outline]/tool-group-root:pt-3",
          "group-data-[variant=muted]/tool-group-root:mt-3 group-data-[variant=muted]/tool-group-root:border-t group-data-[variant=muted]/tool-group-root:px-4 group-data-[variant=muted]/tool-group-root:pt-3",
          "group-data-[variant=ghost]/tool-group-root:mt-3 group-data-[variant=ghost]/tool-group-root:gap-3",
        )}
      >
        {children}
      </div>
    </CollapsibleContent>
  );
}

type ToolGroupComponent = FC<
  PropsWithChildren<{ startIndex: number; endIndex: number }>
> & {
  Root: typeof ToolGroupRoot;
  Trigger: typeof ToolGroupTrigger;
  Content: typeof ToolGroupContent;
};

function sameStrings(a: readonly string[], b: readonly string[]): boolean {
  return (
    a.length === b.length && a.every((value, index) => value === b[index])
  );
}

const ToolGroupImpl: FC<
  PropsWithChildren<{ startIndex: number; endIndex: number }>
> = ({ children, startIndex, endIndex }) => {
  const toolCount = endIndex - startIndex + 1;
  const containsUngroupedTool = useMessageMemo(
    (message) =>
      message.parts.slice(startIndex, endIndex + 1).some(holdsOwnOutput),
    [startIndex, endIndex],
  );
  // Force the group open while any call awaits confirmation, so the prompt is never hidden.
  const toolConfirmations = useChatRuntimeStore((s) => s.toolConfirmations);
  const hasPendingConfirmation = useMessageMemo(
    (message) =>
      message.parts
        .slice(startIndex, endIndex + 1)
        .some((part) => awaitsConfirmation(part, toolConfirmations)),
    [startIndex, endIndex, toolConfirmations],
  );
  const messageRunning = useAuiState(
    ({ message }) => message.status?.type === "running",
  );
  // Still working: a part inherits the message status until it has a result, so the group goes
  // quiet once every call in it has one, without waiting for the rest of the turn.
  const groupRunning = useMessageMemo(
    (message) =>
      message.status?.type === "running" &&
      message.parts
        .slice(startIndex, endIndex + 1)
        .some(
          (part) =>
            part.type === "tool-call" &&
            (part as { result?: unknown }).result === undefined,
        ),
    [startIndex, endIndex],
  );
  // Only collapsed suppresses the forced opens below. Auto and expanded want it open anyway.
  const collapseByDefault = useChatPreferencesStore(
    (state) => state.toolVisibility === "collapsed",
  );
  const paneScope = useToolPaneScope();
  const unresolvedScope = useUnresolvedToolPaneScope();
  const toolCallIds = useMessageMemo(
    (message) =>
      message.parts
        .slice(startIndex, endIndex + 1)
        .flatMap((part) =>
          part.type === "tool-call" ? [part.toolCallId] : [],
        ),
    [startIndex, endIndex],
    sameStrings,
  );
  // Either scope: a first turn writes under the unresolved scope for its whole life.
  const liveKeys = useMemo(
    () =>
      toolCallIds.flatMap((id) => [
        toolOutputKey(paneScope, id),
        toolOutputKey(unresolvedScope, id),
      ]),
    [toolCallIds, paneScope, unresolvedScope],
  );
  // Select the boolean, not the map: each tool_output replaces the map and would re-render every group.
  const hasLiveOutput = useChatRuntimeStore((s) =>
    liveKeys.some((key) =>
      Object.prototype.hasOwnProperty.call(s.toolLiveOutput, key),
    ),
  );
  // Keep the group open once forced so allow/deny does not snap it shut between calls. Only latch
  // what could have forced it, or turning collapsed off would snap them all open.
  const forcedOpenRef = useRef(false);
  if (hasPendingConfirmation || (hasLiveOutput && !collapseByDefault)) {
    forcedOpenRef.current = true;
  }
  const forceOpen =
    hasPendingConfirmation ||
    (!collapseByDefault &&
      ((hasLiveOutput && messageRunning) ||
        (forcedOpenRef.current && messageRunning)));

  // With the fold preference on, this run shows only while the turn's first thinking block is open;
  // own-output and awaiting calls are never folded.
  const foldToolActivity = useChatPreferencesStore((state) =>
    foldIsActive(state.foldToolActivityIntoThinking, state.toolVisibility),
  );
  const roundKey = useMessageMemo(
    (message) => {
      const reasoningEnd = governingReasoningEnd(message.parts, startIndex);
      return reasoningEnd === null
        ? null
        : reasoningRoundKey(message.id, reasoningEnd);
    },
    [startIndex],
  );
  // Stable identity of this group's tool work: message + first child + generation.
  // Changes only when the work is replaced (regenerate/retry/restore), never on appends.
  const intentKey = useMessageMemo(
    (message) => {
      const part = message.parts[startIndex] as
        | { type: string; toolCallId?: string; generationToolCallId?: string }
        | undefined;
      if (part?.type !== "tool-call") return null;
      // Distinct from the first card's key: the group and its first card carry
      // separate hand-set intents and must not clobber each other in the store.
      // No startIndex: a positional shift (compaction, pre-group insert) is not a
      // replaced work and must not drop the group's hand-set intent.
      return `${message.id}:group:${part.toolCallId}:${part.generationToolCallId ?? ""}`;
    },
    [startIndex],
  );
  // Did a member card get hand-opened before this group mounted? Wrapping single
  // calls into a group remounts the cards, so the group inherits that intent here.
  const memberHandOpen = useMessageMemo(
    (message) =>
      message.parts
        .slice(startIndex, endIndex + 1)
        .some(
          (part) =>
            part.type === "tool-call" &&
            recallToolIntent(
              `${message.id}:${part.toolCallId}:${(part as { generationToolCallId?: string }).generationToolCallId ?? ""}`,
            ) === true,
        ),
    [startIndex, endIndex],
  );
  const roundOpen = useReasoningRoundStore((state) =>
    roundKey === null ? true : (state.open[roundKey] ?? false),
  );
  const underThinking = foldToolActivity && roundKey !== null;
  const exempt = containsUngroupedTool || hasPendingConfirmation;
  // Last thing under the block, with the answer right after: close the trace with a rule.
  const closesTrace = useMessageMemo(
    (message) => endsFoldedSpan(message.parts, endIndex),
    [endIndex],
  );

  // Render these directly so their persistent content never hides in a collapsed group.
  const group =
    toolCount <= 1 || containsUngroupedTool ? (
      <>{children}</>
    ) : (
      <ToolGroupRoot
        open={forceOpen ? true : undefined}
        defaultOpen={groupRunning}
        intentKey={intentKey ?? undefined}
        inheritOpen={memberHandOpen}
      >
        <ToolGroupTrigger
          count={toolCount}
          data-chat-part-start={startIndex}
          data-chat-part-end={endIndex}
        />
        <ToolGroupContent>{children}</ToolGroupContent>
      </ToolGroupRoot>
    );

  if (!underThinking) {
    return group;
  }

  // Hidden rather than unmounted, so opening keeps cards, scroll positions and live output intact.
  return (
    <div
      data-slot="tool-run-under-thinking"
      className={cn(!(roundOpen || exempt) && "hidden")}
    >
      {group}
      {closesTrace && (
        <div
          data-slot="reasoning-end-rule"
          aria-hidden={true}
          className={cn("mt-4 border-border border-t", !roundOpen && "hidden")}
        />
      )}
    </div>
  );
};

const ToolGroup = memo(ToolGroupImpl) as unknown as ToolGroupComponent;

ToolGroup.displayName = "ToolGroup";
ToolGroup.Root = ToolGroupRoot;
ToolGroup.Trigger = ToolGroupTrigger;
ToolGroup.Content = ToolGroupContent;

export {
  ToolGroup,
  ToolGroupRoot,
  ToolGroupTrigger,
  ToolGroupContent,
  toolGroupVariants,
};
