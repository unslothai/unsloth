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
import { GenerativeUiErrorBoundary } from "./error-boundary.tsx";
import { readOpenUiPayload } from "./payload.ts";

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
      className={`my-2 overflow-hidden rounded-xl border ${
        tone === "error"
          ? "border-destructive/40 bg-destructive/5"
          : "border-border/70 bg-muted/10"
      }`}
    >
      <div className="flex items-center gap-2 border-b border-border/60 px-3 py-1.5 text-ui-11 font-medium text-muted-foreground">
        <HugeiconsIcon
          icon={SparklesIcon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0"
        />
        <span>{label}</span>
      </div>
      <div className="px-3 py-2.5">{children}</div>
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
  status,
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
    errors: readonly string[];
  }>({ ui: "", errors: [] });
  const renderErrors =
    renderErrorState.ui === payload.ui ? renderErrorState.errors : [];
  const threadRunning = useAuiState(({ thread }) => thread.isRunning);
  const streaming = running || propStatus.ui === "streaming";

  const onError = useCallback(
    (errors: readonly { message: string }[]) => {
      setRenderErrorState({
        ui: payload.ui,
        errors: errors.map((error) => error.message),
      });
    },
    [payload.ui],
  );

  const sendFollowUp = useCallback(
    (message: string) => {
      // A turn that is already running would race the model; ignore the click.
      if (threadRunning) return;
      const composer = aui.composer();
      const draft = composer.getState();
      // Never send a half-written draft or a staged attachment along with the click.
      if (draft.text.trim().length > 0 || draft.attachments.length > 0) {
        toast.info("Finish or clear your draft before using the interface", {
          description: "The generated action sends its own message.",
        });
        return;
      }
      composer.setText(message);
      try {
        void Promise.resolve(composer.send()).catch((error) => {
          console.error("[generative-ui] follow-up failed", error);
        });
      } catch (error) {
        console.error("[generative-ui] follow-up failed", error);
      }
    },
    [aui, threadRunning],
  );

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

  if (!payload.ui) {
    return (
      <Frame label="Generative UI">
        <Loading streaming={streaming} />
      </Frame>
    );
  }

  const failed = renderErrors.length > 0 && !streaming;
  const fallback = (
    <Fallback
      ui={payload.ui}
      reason={renderErrors[0] ?? "The generated interface was not valid."}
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
