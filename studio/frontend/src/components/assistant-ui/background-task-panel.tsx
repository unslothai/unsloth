// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useEffect, useRef, useState } from "react";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  BACKGROUND_TAIL_LINES,
  backgroundHandoffOutput,
  backgroundLookupSummary,
  formatTaskDurationLong,
  stopBackgroundTask,
  type BackgroundTask,
  type BackgroundTaskLookup,
} from "@/features/chat";
import { toastError } from "@/shared/toast";
import { CopyBtn } from "./tool-code-cell";
import { ToolOutputText } from "./tool-output-text";

const TAIL_LINES = BACKGROUND_TAIL_LINES;

/** The newest output stays in view as it grows, unless the user scrolled up to read. */
function TailPane({ text }: { text: string }) {
  const scrollRef = useRef<HTMLPreElement>(null);
  const pinnedToBottom = useRef(true);

  useEffect(() => {
    const el = scrollRef.current;
    if (el && pinnedToBottom.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [text]);

  return (
    <pre
      ref={scrollRef}
      onScroll={() => {
        const el = scrollRef.current;
        if (el) {
          pinnedToBottom.current =
            el.scrollHeight - el.scrollTop - el.clientHeight < 40;
        }
      }}
      className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap break-words font-mono text-xs"
    >
      <ToolOutputText text={text} />
    </pre>
  );
}

function StopTaskButton({
  task,
  onStopped,
}: {
  task: BackgroundTask;
  onStopped: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [stopping, setStopping] = useState(false);
  const firstLine = task.command.split("\n")[0]?.slice(0, 120) ?? "";

  const stop = async () => {
    setStopping(true);
    try {
      await stopBackgroundTask(task.id);
      setOpen(false);
      onStopped();
    } catch {
      toastError("Could not stop the background task");
    } finally {
      setStopping(false);
    }
  };

  return (
    <AlertDialog open={open} onOpenChange={setOpen}>
      <Button
        type="button"
        variant="ghost"
        size="xs"
        aria-label={`Stop background task ${task.label}`}
        onClick={() => setOpen(true)}
      >
        Stop
      </Button>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Stop this background task?</AlertDialogTitle>
          <AlertDialogDescription>
            <code className="break-all">{firstLine}</code> has been running for{" "}
            {formatTaskDurationLong(task.elapsedS)}. Stopping it ends the process
            and anything it started. The output so far is kept.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep running</AlertDialogCancel>
          <AlertDialogAction
            onClick={(event) => {
              event.preventDefault();
              void stop();
            }}
            disabled={stopping}
            variant="destructive"
          >
            {stopping ? "Stopping…" : "Stop task"}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

/** Body of a python/terminal card whose call moved to the background: state, live tail, Stop. */
export function BackgroundTaskPanel({
  lookup,
  refresh,
  resultText,
}: {
  lookup: BackgroundTaskLookup;
  refresh: () => void;
  resultText: string;
}) {
  const handoffOutput = backgroundHandoffOutput(resultText);

  const task = lookup.status === "ready" ? lookup.task : null;
  const summary = backgroundLookupSummary(lookup);
  const output = task ? task.tail || handoffOutput : handoffOutput;
  const truncated = task != null && task.outputLines > TAIL_LINES;

  return (
    <div className="mt-2" data-slot="background-task-panel">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">
          <span role="status">{summary}</span>
          {task?.state === "running" && (
            <span className="sr-only"> (task {task.label})</span>
          )}
        </span>
        <div className="flex items-center gap-1">
          {output && <CopyBtn text={output} />}
          {task?.state === "running" && (
            <StopTaskButton task={task} onStopped={refresh} />
          )}
        </div>
      </div>
      {lookup.status === "gone" && (
        <p className="mt-1 text-xs text-muted-foreground">
          Its record is gone: Unsloth restarted, or the task ended long
          ago. This is the output from when it moved to the background.
        </p>
      )}
      {task?.note && (
        <p className="mt-1 text-xs text-muted-foreground">{task.note}</p>
      )}
      {truncated && (
        <p className="mt-1 text-xs text-muted-foreground">
          Last {TAIL_LINES} of {task.outputLines.toLocaleString()} lines
        </p>
      )}
      {output ? <TailPane text={output} /> : null}
    </div>
  );
}
