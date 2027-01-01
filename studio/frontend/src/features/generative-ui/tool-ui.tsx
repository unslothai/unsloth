// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isToolCallCancelled,
  isToolCallRunning,
} from "@/components/assistant-ui/tool-arg-text";
import { toast } from "@/lib/toast";
import {
  type ToolCallMessagePartComponent,
  useAui,
  useAuiState,
  useToolArgsStatus,
} from "@assistant-ui/react";
import { SparklesIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Suspense, lazy, memo, useCallback, useMemo, useState } from "react";
import type { ReactNode } from "react";
import type { ActionEvent, OpenUIError } from "@openuidev/react-lang";
import { GenerativeUiErrorBoundary } from "./error-boundary.tsx";
import { readOpenUiPayload } from "./payload.ts";
import { GENERATIVE_UI_TOOL_NAME, isOpenUiAccepted } from "./types.ts";

const LazyRenderer = lazy(() => import("./renderer.tsx"));

function Frame({
  children,
  label,
  tone = "normal",
}: {
  children: ReactNode;
  label: string;
  tone?: "normal" | "error";
}) {
  return (
    <section
      aria-label={label}
      className={`my-1.5 overflow-hidden rounded-xl border ${
        tone === "error"
          ? "border-destructive/40 bg-destructive/5"
          : "border-border/70 bg-muted/10"
      }`}
    >
      <div className="flex items-center gap-2 border-b border-border/60 px-2.5 py-1 text-ui-11 font-medium text-muted-foreground">
        <HugeiconsIcon
          icon={SparklesIcon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0"
        />
        <span>{label}</span>
      </div>
      <div className="px-2.5 py-2">{children}</div>
    </section>
  );
}

function Loading({ streaming }: { streaming: boolean }) {
  return (
    <output
      className="flex items-center gap-2.5 py-1 text-sm text-muted-foreground"
      aria-live="polite"
    >
      <span className="inline-block size-2 animate-pulse rounded-full bg-primary" />
      <span>{streaming ? "Building interface…" : "Preparing interface…"}</span>
    </output>
  );
}

function Fallback({
  ui,
  reason,
}: {
  ui: string;
  reason: string;
}) {
  return (
    <div className="space-y-2">
      <p className="text-sm text-foreground">
        This interface could not be displayed.
      </p>
      <p className="text-xs text-muted-foreground">{reason}</p>
      {ui.length > 0 && (
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer select-none underline underline-offset-4 hover:text-foreground">
            View generated interface source
          </summary>
          <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-wash-3 p-2 font-mono text-ui-11 text-foreground/80">
            {ui}
          </pre>
        </details>
      )}
    </div>
  );
}

const GenerativeUiToolUIImpl: ToolCallMessagePartComponent = ({
  args,
  result,
  status,
  toolCallId,
}) => {
  const aui = useAui();
  const running = isToolCallRunning(status);
  const cancelled = isToolCallCancelled(status);
  const { propStatus } = useToolArgsStatus<{ ui?: string }>();
  const payload = useMemo(() => readOpenUiPayload(args), [args]);
  // Parser errors belong to the program they were reported for: a streamed
  // update must not inherit the previous version's failure.
  const [renderErrorState, setRenderErrorState] = useState<{
    ui: string;
    errors: readonly OpenUIError[];
  }>({ ui: "", errors: [] });
  const renderErrors =
    renderErrorState.ui === payload.ui ? renderErrorState.errors : [];
  const threadRunning = useAuiState(({ thread }) => thread.isRunning);
  const streaming = running || propStatus.ui === "streaming";
  // Positive acceptance, not a list of failure wordings: a settled program the server never
  // checked (tool budget, tool_choice "none", skipped, no result) must not become interactive.
  const accepted = isOpenUiAccepted(result);

  const onError = useCallback(
    (errors: readonly OpenUIError[]) => {
      setRenderErrorState({ ui: payload.ui, errors });
    },
    [payload.ui],
  );

  // The backend rejects a program before it reaches the renderer; when the model
  // repaired it later in the same turn, the rejected attempt stays silent.
  const backendError =
    status?.type === "complete" &&
    typeof result === "string" &&
    result.startsWith("Error:")
      ? result
      : null;
  const repairedLater = useAuiState(({ message }) => {
    const index = message.content.findIndex(
      (part) => part.type === "tool-call" && part.toolCallId === toolCallId,
    );
    return (
      index !== -1 &&
      message.content
        .slice(index + 1)
        .some(
          (part) =>
            part.type === "tool-call" &&
            part.toolName === GENERATIVE_UI_TOOL_NAME &&
            part.result !== "OpenUI submission skipped.",
        )
    );
  });

  const sendFollowUp = useCallback(
    (message: string, { params, formState }: ActionEvent) => {
      // A turn that is already running would race the model; ignore the click. A preview
      // the server has not accepted yet sends nothing.
      if (threadRunning || !accepted) return;
      // Inside a message, aui.composer() selects that message's edit composer.
      const draft = aui.thread().composer().getState();
      // Never send a half-written draft or a staged attachment along with the click.
      if (draft.text.trim().length > 0 || draft.attachments.length > 0) {
        toast.info("Finish or clear your draft before using the interface", {
          description: "The generated action sends its own message.",
        });
        return;
      }
      const context = params?.context;
      const hasFields = formState && Object.keys(formState).length > 0;
      const action =
        context !== undefined || hasFields
          ? { context, formState: hasFields ? formState : undefined }
          : undefined;
      try {
        // Append a user turn directly so the composer draft and displayed text stay separate.
        aui.thread().append({
          role: "user",
          content: [{ type: "text", text: message }],
          metadata: { custom: action ? { generativeUiAction: action } : {} },
        });
      } catch (error) {
        console.error("[generative-ui] follow-up failed", error);
      }
    },
    [aui, threadRunning, accepted],
  );

  if (result === "OpenUI submission skipped.") return null;

  if (
    (backendError || payload.error || renderErrors.length > 0 || !accepted) &&
    repairedLater &&
    !streaming
  ) {
    return null;
  }

  if (backendError && !streaming) {
    return (
      <Frame label="Generative UI" tone="error">
        <Fallback ui={payload.ui} reason={backendError} />
      </Frame>
    );
  }

  if (payload.error && !streaming) {
    return (
      <Frame label="Generative UI" tone="error">
        <Fallback ui={payload.ui} reason={payload.error} />
      </Frame>
    );
  }

  if (cancelled) {
    return (
      <Frame label="Generative UI" tone="error">
        <Fallback
          ui={payload.ui}
          reason="Generation stopped before the interface was complete."
        />
      </Frame>
    );
  }

  if (!streaming && !accepted) {
    return (
      <Frame label="Generative UI" tone="error">
        <Fallback
          ui={payload.ui}
          reason="Unsloth did not run its checks on this interface."
        />
      </Frame>
    );
  }

  if (payload.error || !payload.ui) {
    return (
      <Frame label="Generative UI">
        <Loading streaming={streaming} />
      </Frame>
    );
  }

  const failed = !streaming && renderErrors.some(
    ({ code, severity }) =>
      severity !== "warning" &&
      (code === "no-root" || code === "parse-exception" || code === "parse-failed"),
  );
  const degraded = !streaming && renderErrors.some(
    ({ code, severity }) => severity !== "warning" && code !== "excess-args",
  );
  const fallback = (
    <Fallback
      ui={payload.ui}
      reason="The generated program could not be parsed or rendered."
    />
  );

  return (
    <Frame
      label={streaming ? "Generating interface…" : "Generative UI"}
      tone={failed ? "error" : "normal"}
    >
      {failed ? (
        fallback
      ) : (
        <GenerativeUiErrorBoundary resetKey={payload.ui} fallback={fallback}>
          <Suspense fallback={<Loading streaming={streaming} />}>
            <LazyRenderer
              ui={payload.ui}
              isStreaming={streaming}
              onAction={sendFollowUp}
              onError={onError}
            />
            {degraded && (
              <p role="status" className="mt-2 text-xs text-muted-foreground">
                Some generated values or components are unavailable. Check calculation inputs or regenerate the interface.
              </p>
            )}
          </Suspense>
        </GenerativeUiErrorBoundary>
      )}
    </Frame>
  );
};

export const GenerativeUiToolUI = memo(
  GenerativeUiToolUIImpl,
) as unknown as ToolCallMessagePartComponent;
GenerativeUiToolUI.displayName = "GenerativeUiToolUI";
