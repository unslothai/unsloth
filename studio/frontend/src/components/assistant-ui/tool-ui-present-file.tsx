// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

// The present_file tool card: a thin wrapper over the chat feature's PresentFileCards — persisted
// result -> cards, a failed call -> an error card, a running call -> a skeleton. Chips are the
// complete record of what a tool wrote; cards are the intentional handover.

import { FileEmpty02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ToolCallMessagePartComponent } from "@assistant-ui/react";
import { memo } from "react";

import { PresentFileCards } from "@/features/chat";

import { isToolCallRunning } from "./tool-arg-text";
import { type SandboxFile, isSandboxToolResult } from "./sandbox-files";

function PresentFileErrorCard({ message }: { message: string }) {
  return (
    <div className="relative my-2 flex min-h-[calc(52px*var(--ui-space-scale,1))] w-full max-w-md items-center overflow-hidden rounded-lg border border-border/70 bg-muted/15 px-3 py-2 text-left dark:bg-muted/10">
      <div className="relative z-10 flex min-w-0 flex-1 items-center gap-2.5">
        <HugeiconsIcon
          icon={FileEmpty02Icon}
          strokeWidth={1.75}
          className="size-5 shrink-0 text-muted-foreground"
        />
        <span className="grid min-w-0 flex-1 gap-1">
          <span className="truncate text-sm font-medium leading-tight text-foreground">
            Could not present files
          </span>
          <span className="truncate text-ui-11 leading-none text-muted-foreground">{message}</span>
        </span>
      </div>
    </div>
  );
}

function PresentFileSkeleton() {
  return (
    <div className="my-2 flex w-full max-w-xl items-center gap-3.5 rounded-2xl border border-border/70 bg-muted/15 py-3 pl-3 pr-3.5 dark:bg-muted/10">
      <span className="flex size-12 shrink-0 items-center justify-center rounded-full bg-muted">
        <HugeiconsIcon
          icon={FileEmpty02Icon}
          strokeWidth={1.75}
          className="size-6 text-muted-foreground"
        />
      </span>
      <span className="grid min-w-0 flex-1 gap-1">
        <span className="truncate text-ui-15 font-medium leading-tight text-foreground">
          Presenting files
        </span>
        <span className="truncate text-sm leading-tight text-muted-foreground">
          <span className="shimmer motion-reduce:animate-none">Preparing…</span>
        </span>
      </span>
    </div>
  );
}

const PresentFileToolUIImpl: ToolCallMessagePartComponent = ({ args, result, status }) => {
  // A successful call persists the {text, sessionId, images, files} wrapper; cards render from it.
  if (isSandboxToolResult(result)) {
    const { sessionId, files } = result as { sessionId: string; files?: SandboxFile[] };
    if (files && files.length > 0) {
      // The archive name is the model's, carried on the call's args so it survives reloads.
      const zipName = (args as { zip_name?: unknown } | undefined)?.zip_name;
      return (
        <PresentFileCards
          sessionId={sessionId}
          files={files}
          zipName={typeof zipName === "string" ? zipName : undefined}
        />
      );
    }
  }
  // A failed call (no file existed) persists a plain "Error:" string: the stream adapter only builds
  // the {text, sessionId, images, files} wrapper when the envelope lists at least one file, so this
  // error branch is reachable, exactly as render_html's is.
  if (typeof result === "string" && result.startsWith("Error:")) {
    return <PresentFileErrorCard message={result.slice("Error:".length).trim()} />;
  }
  if (isToolCallRunning(status)) {
    return <PresentFileSkeleton />;
  }
  return null;
};

export const PresentFileToolUI = memo(PresentFileToolUIImpl) as unknown as ToolCallMessagePartComponent;
PresentFileToolUI.displayName = "PresentFileToolUI";
