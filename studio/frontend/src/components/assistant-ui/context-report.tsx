// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ContextView,
  type RenderContextUsage,
  branchSignature,
  contextBreakdownKey,
  contextBreakdownScope,
  countContext,
  contextReportBranch,
  deriveContextView,
  isThreadIncognito,
  shownContextReport,
  useChatRuntimeStore,
  useContextReportStore,
} from "@/features/chat";
import type { ComponentProps } from "react";
import { ContextMemory } from "./context-memory";
import { ChatAutoCompact } from "@/features/chat/components/auto-compact-control";
import { useT } from "@/i18n";
import { ContextSummary } from "@/components/context-summary";
import { useAui, useAuiState } from "@assistant-ui/react";
import { XIcon } from "lucide-react";
import {
  type FC,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

// An error without a message: the model or branch changed while counting.
type Count =
  | { state: "loading" }
  | { state: "measured" }
  | { state: "done"; view: ContextView }
  | { state: "error"; message?: string };

export const ContextReport: FC = () => {
  const threadKey = useAuiState(({ threadListItem }) => threadListItem.id);
  const messages = useAuiState(({ thread }) => thread.messages);
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const request = useContextReportStore((s) => s.report);
  const branch = useMemo(() => contextReportBranch(messages), [messages]);
  const report = shownContextReport(request, threadKey, branch, checkpoint);
  const dismissContext = useContextReportStore((s) => s.dismissContext);
  useEffect(() => {
    if (
      request?.threadKey === threadKey &&
      !report &&
      useContextReportStore.getState().report === request
    ) {
      dismissContext();
    }
  }, [request, threadKey, report, dismissContext]);
  return report ? (
    <ContextCard key={report.nonce} onDismiss={dismissContext} />
  ) : null;
};

export function ContextPanel({
  cloud,
  renderUsage,
  memoryContextLength,
  memoryConnection,
  autoCompact,
  compactAt,
}: {
  cloud: boolean;
  renderUsage: RenderContextUsage;
  memoryContextLength: number | null;
  memoryConnection?: ComponentProps<typeof ContextMemory>["connection"];
  autoCompact?: ComponentProps<typeof ChatAutoCompact> | null;
  compactAt?: number | null;
}) {
  const t = useT();
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const incognito = useChatRuntimeStore((s) => s.incognito);
  const temporary = incognito || (remoteId && isThreadIncognito(remoteId));
  const [memoryRevision, setMemoryRevision] = useState(0);
  const [technicalHost, setTechnicalHost] = useState<HTMLElement | null>(null);
  return (
    <>
      <PanelUsage
        key={memoryRevision}
        cloud={cloud}
        renderUsage={renderUsage}
        compactAt={compactAt}
        technicalHost={technicalHost}
        autoCompact={
          autoCompact ? (
            <ChatAutoCompact {...autoCompact} compactAt={compactAt} />
          ) : null
        }
      />
      {temporary ? (
        <p className="border-t border-border/60 pt-2.5 text-xs text-muted-foreground">
          {t("context.memoryTemporary")}
        </p>
      ) : (
        <ContextMemory
          key={remoteId ?? ""}
          threadId={remoteId}
          contextLength={memoryContextLength}
          connection={memoryConnection}
          onChange={() => setMemoryRevision((old) => old + 1)}
        />
      )}
      <div ref={setTechnicalHost} className="text-ui-13 leading-5 empty:hidden" />
    </>
  );
}

const PanelUsage: FC<{
  cloud: boolean;
  renderUsage: RenderContextUsage;
  compactAt?: number | null;
  autoCompact?: ReactNode;
  technicalHost?: HTMLElement | null;
}> = ({ cloud, renderUsage, compactAt, autoCompact, technicalHost }) => {
  const t = useT();
  const running = useChatRuntimeStore((s) =>
    Object.values(s.runningByThreadId).some(Boolean),
  );
  const loaded = useChatRuntimeStore(
    (s) => !s.modelLoading && s.loadedContextLength != null,
  );
  const epoch = useChatRuntimeStore((s) => s.queuedSettingsEpoch);
  const threadKey = useAuiState(({ threadListItem }) => threadListItem.id);
  const settled = useAuiState(({ thread }) =>
    thread.isLoading || thread.isRunning ? null : thread.messages,
  );
  if (cloud || !loaded || running || !settled) {
    return (
      <ContextSummary>
        {renderUsage()}
        {!cloud && running ? (
          <p className="text-xs text-muted-foreground">
            {t("context.waitForResponse")}
          </p>
        ) : null}
        {autoCompact}
      </ContextSummary>
    );
  }
  return (
    <ContextCard
      key={JSON.stringify([threadKey, contextReportBranch(settled), epoch])}
      renderUsage={renderUsage}
      compactAt={compactAt}
      autoCompact={autoCompact}
      technicalHost={technicalHost}
    />
  );
};

const ContextCard: FC<{
  onDismiss?: () => void;
  renderUsage?: RenderContextUsage;
  compactAt?: number | null;
  autoCompact?: ReactNode;
  technicalHost?: HTMLElement | null;
}> = ({ onDismiss, renderUsage, compactAt: liveCompactAt, autoCompact, technicalHost }) => {
  const t = useT();
  const aui = useAui();
  const panel = !!renderUsage;
  const ref = useRef<HTMLElement>(null);
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  // The report describes the branch it was asked under.
  const branch = useMemo(() => aui.thread().getState().messages, [aui]);
  const cached = useMemo(() => {
    const runtime = useChatRuntimeStore.getState();
    const key = contextBreakdownKey(contextBreakdownScope(runtime), branchSignature(branch));
    const { breakdown: reuse, breakdownKey } = useContextReportStore.getState();
    const usage = runtime.contextUsage;
    const shownTotal = usage?.recountedTokens ?? usage?.contextTokens ?? usage?.totalTokens ?? null;
    const fresh =
      reuse && breakdownKey === key && reuse.used === shownTotal && reuse.window === runtime.loadedContextLength;
    return { key, view: fresh ? reuse : null };
  }, [branch]);
  const [count, setCount] = useState<Count>(() =>
    cached.view ? { state: "done", view: cached.view } : { state: "loading" },
  );

  useEffect(() => {
    if (onDismiss) ref.current?.scrollIntoView({ block: "nearest" });
  }, [onDismiss]);
  useEffect(() => {
    if (cached.view) return;
    let cancelled = false;
    countContext(
      branch,
      remoteId ?? undefined,
      () => aui.thread().getState().messages,
    ).then(
      (counted) => {
        if (cancelled) return;
        if (counted?.replayOnly && panel) {
          setCount({ state: "measured" });
          return;
        }
        const view =
          counted &&
          deriveContextView(
            counted,
            useChatRuntimeStore.getState().loadedContextLength,
          );
        if (view) useContextReportStore.getState().setBreakdown(view, cached.key);
        setCount(view ? { state: "done", view } : { state: "error" });
      },
      (error: unknown) => {
        if (cancelled) return;
        setCount({
          state: "error",
          message: error instanceof Error ? error.message : String(error),
        });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [aui, branch, cached, remoteId, panel]);

  if (renderUsage && (count.state === "measured" || count.state === "loading")) {
    return (
      <ContextSummary>
        {renderUsage()}
        {count.state === "loading" && (
          <p role="status" className="text-xs text-muted-foreground">{t("context.loading")}</p>
        )}
        {autoCompact}
      </ContextSummary>
    );
  }
  const view = count.state === "done" ? count.view : null;
  const shownCompactAt = liveCompactAt ?? view?.compactAt?.tokens;
  const labels = {
    system: t("context.systemPrompt"),
    memory: t("context.memoryFacts"),
    skills: t("context.skillCatalog"),
    messages: t("context.messages"),
  };
  const colors = {
    system: "var(--color-violet-400)",
    tools: "var(--color-amber-400)",
    mcp: "var(--color-teal-400)",
    skills: "var(--color-indigo-400)",
    memory: "var(--color-orange-400)",
    messages: "var(--color-sky-400)",
  };
  return (
    <ContextSummary
      ref={ref}
      exactCounts={!renderUsage}
      technicalDetails={view ? renderUsage?.(false) : undefined}
      technicalHost={technicalHost}
      beforeDetails={autoCompact}
      className={
        onDismiss &&
        "mx-auto mb-4 w-full max-w-(--thread-content-max-width) rounded-[16px] border border-border/70 bg-muted/20 px-5 py-3"
      }
      data={
        view
          ? {
              used: view.used,
              capacity: view.window,
              compactAt: shownCompactAt,
              reserve: shownCompactAt && shownCompactAt < view.window ? {
                tokens: view.window - shownCompactAt,
                label: t("context.replySpace"),
                freeLabel: t("context.availableBeforeCompaction"),
              } : undefined,
              inventories: [
                { key: "mcp-servers", label: t("context.connectors"), items: view.mcpServers },
                { key: "deferred-mcp", label: t("context.deferredMcp"), items: view.deferredMcp },
              ],
              prompt: view.prompt,
              segments: view.segments.map(({ key, tokens, names }) => ({
                key,
                tokens,
                label: key === "mcp"
                  ? t("context.mcpTools", { count: names?.length ?? 0 })
                  : key === "tools"
                    ? t(view.segments.some((s) => s.key === "mcp") ? "context.otherTools" : "context.tools", { count: names?.length ?? 0 })
                    : labels[key],
                color: colors[key],
                detail: names?.length ? (
                  <ul>{names.map((name) => <li key={name}>{name}</li>)}</ul>
                ) : undefined,
              })),
            }
          : undefined
      }
      status={
        count.state === "error"
          ? count.message
            ? t("context.failed", { error: count.message })
            : t("context.modelChanged")
          : t("context.loading")
      }
      action={
        onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label={t("common.close")}
            className="rounded-full p-1 text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:bg-accent"
          >
            <XIcon className="size-3.5" />
          </button>
        )
      }
    >
      {!view && renderUsage?.()}
    </ContextSummary>
  );
};
