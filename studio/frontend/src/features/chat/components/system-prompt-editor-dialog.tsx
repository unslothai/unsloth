// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { BracesIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useId, useRef, useState } from "react";
import { getPromptVariablesError } from "../utils/prompt-variables";

const PROMPT_VARIABLE_PATTERN = /{{\s*[a-zA-Z_$][a-zA-Z0-9_$.-]*\s*}}/;

export type SystemPromptEditorValue = {
  systemPrompt: string;
  systemVariables: string;
};

// Only what was edited, so the rest follows a change made elsewhere.
export type SystemPromptEditorDraft = Partial<SystemPromptEditorValue> & {
  clearDefault?: boolean;
  over?: SystemPromptEditorValue;
};

/** An edit typed over another prompt (another model's, a preset picked since) must not cover this one. */
function draftOver(
  draft: SystemPromptEditorDraft | null | undefined,
  saved: SystemPromptEditorValue,
): SystemPromptEditorDraft | null | undefined {
  const over = draft?.over;
  if (!over) return draft;
  return {
    clearDefault: draft.clearDefault,
    systemPrompt: over.systemPrompt === saved.systemPrompt ? draft.systemPrompt : undefined,
    systemVariables: over.systemVariables === saved.systemVariables ? draft.systemVariables : undefined,
  };
}

type SystemPromptEditorDialogProps = SystemPromptEditorValue & {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onSave: (value: SystemPromptEditorValue, clearDefault?: boolean) => void | Promise<void>;
  clearLabel?: string;
  canClearDefault?: boolean;
  saveDisabled?: boolean;
  /** An unsaved edit held by the caller, so it survives the window closing. */
  draft?: SystemPromptEditorDraft | null;
  onDraftChange?: (draft: SystemPromptEditorDraft | null) => void;
  /** Cancel, for a caller whose own text the draft was typed over. */
  onDiscard?: () => void;
  title: string;
  description: string;
  helperText: string;
};

export function SystemPromptEditorDialog({
  open,
  onOpenChange,
  onSave,
  onDiscard,
  ...bodyProps
}: SystemPromptEditorDialogProps) {
  const { onDraftChange } = bodyProps;
  const [saving, setSaving] = useState(false);
  const openSession = useRef(0);
  useEffect(() => {
    openSession.current += 1;
    return () => {
      openSession.current += 1;
    };
  }, [open]);
  async function save(value: SystemPromptEditorValue, clearDefault?: boolean) {
    const session = openSession.current;
    setSaving(true);
    try {
      await onSave(value, clearDefault);
      onDraftChange?.(null);
      if (openSession.current === session) onOpenChange(false);
    } catch (error) {
      toast.error("Couldn’t save the system prompt", {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setSaving(false);
    }
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="corner-squircle dialog-soft-surface sm:max-w-3xl">
        {/* Content remounts on every open, so it starts from the draft or the saved value. */}
        <SystemPromptEditorBody
          {...bodyProps}
          saving={saving}
          onSave={save}
          onCancel={() => {
            if (onDiscard) onDiscard();
            else onDraftChange?.(null);
            onOpenChange(false);
          }}
        />
      </DialogContent>
    </Dialog>
  );
}

function SystemPromptEditorBody({
  systemPrompt,
  systemVariables,
  onSave,
  clearLabel = "Reset",
  canClearDefault,
  saveDisabled,
  saving,
  draft: heldDraft,
  onDraftChange,
  onCancel,
  title,
  description,
  helperText,
}: Omit<SystemPromptEditorDialogProps, "open" | "onOpenChange" | "onDiscard"> & {
  onCancel: () => void;
  saving: boolean;
}) {
  const [draft] = useState(() => draftOver(heldDraft, { systemPrompt, systemVariables }));
  const [promptDraft, setPromptState] = useState(
    draft?.systemPrompt ?? systemPrompt,
  );
  const [variablesDraft, setVariablesState] = useState(
    draft?.systemVariables ?? systemVariables,
  );
  const clearDefaultId = useId();
  const [clearDefault, setClearDefault] = useState(draft?.clearDefault);
  // Clear includes an inherited default. An ordinary edit stays in the chat unless opted in.
  const includeNewChats = Boolean(canClearDefault && (clearDefault ?? Boolean(promptDraft)));
  // What the window opened on: an untouched field must not be kept when the saved one changes behind it.
  const [opened] = useState({ systemPrompt, systemVariables });
  const keepDraft = (prompt: string, variables: string, includeDefault = clearDefault) =>
    onDraftChange?.({
      systemPrompt: prompt === opened.systemPrompt ? undefined : prompt,
      systemVariables: variables === opened.systemVariables ? undefined : variables,
      clearDefault: includeDefault,
      over: opened,
    });
  const setPromptDraft = (value: string, includeDefault = clearDefault) => {
    setClearDefault(includeDefault);
    setPromptState(value);
    keepDraft(value, variablesDraft, includeDefault);
  };
  const setVariablesDraft = (value: string) => {
    setVariablesState(value);
    keepDraft(promptDraft, value);
  };
  const [variablesOpen, setVariablesOpen] = useState(
    () =>
      variablesDraft.trim().length > 0 ||
      PROMPT_VARIABLE_PATTERN.test(promptDraft),
  );
  const variablesError = getPromptVariablesError(variablesDraft);
  const dirty =
    promptDraft !== systemPrompt || variablesDraft !== systemVariables;

  function save() {
    if (variablesError) {
      toast.error("Fix prompt variables before saving", {
        description: variablesError,
      });
      return;
    }
    void onSave({
      systemPrompt: promptDraft,
      systemVariables: variablesDraft.trim(),
    }, !promptDraft && includeNewChats);
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>{title}</DialogTitle>
        <DialogDescription>{description}</DialogDescription>
      </DialogHeader>
      <div className="space-y-3">
        <div className="space-y-0.5 px-0.5">
          <div className="flex items-center justify-between gap-3">
            <div className="text-ui-11 font-medium">Prompt editor</div>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => setVariablesOpen((open) => !open)}
              className="h-7 gap-1.5 rounded-full px-2.5 text-ui-11 text-muted-foreground"
              aria-expanded={variablesOpen}
            >
              <HugeiconsIcon icon={BracesIcon} className="size-3.5" />
              Variables
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                className={cn(
                  "size-3.5 transition-transform",
                  variablesOpen && "rotate-180",
                )}
              />
            </Button>
          </div>
          <p className="text-ui-11 text-muted-foreground">
            {helperText}
          </p>
        </div>
        {variablesOpen ? (
          <div className="space-y-2 px-0.5">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="space-y-0.5">
                <div className="text-ui-11 font-medium">Prompt variables</div>
                <p className="text-ui-11 text-muted-foreground">
                  Define values as JSON below, then use each key in your
                  prompt, like {"{{ env }}"}.
                </p>
              </div>
              <div className="flex flex-col items-end gap-1">
                <span className="text-ui-10 text-muted-foreground">
                  Built-in, fill in automatically
                </span>
                <div className="flex flex-wrap justify-end gap-1">
                  {["{{$date}}", "{{$time}}", "{{$now}}"].map((token) => (
                    <span
                      key={token}
                      title={
                        token === "{{$date}}"
                          ? `${token} is replaced automatically when you send`
                          : `${token} is replaced automatically when you send, and holds for up to an hour in a chat so its cached prompt is reused`
                      }
                      className="rounded-full bg-muted px-2 py-0.5 font-mono text-ui-10 text-muted-foreground"
                    >
                      {token}
                    </span>
                  ))}
                </div>
              </div>
            </div>
            <Textarea
              value={variablesDraft}
              disabled={saving}
              onChange={(event) => setVariablesDraft(event.target.value)}
              placeholder='{ "env": "staging", "version": "v2.3.1" }'
              fieldSizing="fixed"
              className={cn(
                "min-h-24 font-mono text-xs leading-5 corner-squircle focus-visible:ring-0",
                variablesError &&
                  "ring-1 ring-destructive focus-visible:ring-destructive",
              )}
              rows={5}
              aria-label="Prompt variables JSON"
              aria-invalid={Boolean(variablesError)}
            />
            {variablesError ? (
              <p className="px-1 text-ui-11 text-destructive">
                {variablesError}
              </p>
            ) : (
              <p className="px-1 text-ui-11 text-muted-foreground">
                Names you don&apos;t define are left unchanged, so a stray
                {" {{ typo }} "}stays visible in the prompt.
              </p>
            )}
          </div>
        ) : null}
        {/* Squircle on the wrapper: Chrome leaves a scroll area's own
            corners square. */}
        <div className="corner-squircle overflow-hidden rounded-xl border border-border transition-colors focus-within:border-ring dark:border-transparent dark:focus-within:border-transparent">
          <Textarea
            value={promptDraft}
            disabled={saving}
            onChange={(event) => setPromptDraft(event.target.value)}
            placeholder="You are a helpful assistant..."
            fieldSizing="fixed"
            className="min-h-[min(calc(20rem*var(--ui-space-scale,1)),48dvh)] max-h-[48dvh] overflow-y-auto rounded-none border-0 text-sm leading-6 focus-visible:ring-0"
            rows={14}
            aria-label={title}
          />
        </div>
      </div>
      <DialogFooter className="flex-row flex-wrap items-center gap-x-3 gap-y-2 sm:justify-between">
        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => setPromptDraft("", includeNewChats)}
            disabled={saveDisabled || saving || !promptDraft}
            className="text-muted-foreground"
          >
            {clearLabel}
          </Button>
          {canClearDefault && (
            <label
              htmlFor={clearDefaultId}
              className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground"
            >
              <Checkbox
                id={clearDefaultId}
                checked={includeNewChats}
                onCheckedChange={(checked) => setPromptDraft(promptDraft, checked === true)}
                disabled={saving}
              />
              Also clear for new chats
            </label>
          )}
        </div>
        <div className="ml-auto flex gap-2">
          <Button type="button" variant="ghost" onClick={onCancel}>
            Cancel
          </Button>
          <Button
            type="button"
            onClick={save}
            disabled={saveDisabled || saving || !dirty || Boolean(variablesError)}
          >
            {saving ? "Saving…" : "Save"}
          </Button>
        </div>
      </DialogFooter>
    </>
  );
}
