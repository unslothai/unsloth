// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { type Ref, useMemo } from "react";
import { EDIT_DIFF_MAX_WORDS, countChanges, diffSegments } from "../edit-diff";
import { EDIT_COPY } from "../edit-policy";
import {
  COMPOSER_FIELD_ACTION,
  COMPOSER_FIELD_INPUT,
  ComposerField,
} from "./composer-parts";

export function TranscriptDiffEditor({
  value,
  onChange,
  transcript,
  disabled = false,
  onReset,
  id,
  textareaRef,
}: {
  value: string;
  onChange: (value: string) => void;
  transcript: string;
  disabled?: boolean;
  onReset: () => void;
  id: string;
  textareaRef?: Ref<HTMLTextAreaElement>;
}) {
  const segments = useMemo(
    () => diffSegments(transcript, value),
    [transcript, value],
  );
  const changes = useMemo(
    () => countChanges(transcript, value),
    [transcript, value],
  );
  const hintId = `${id}-hint`;
  const diffId = `${id}-diff`;

  return (
    <ComposerField
      htmlFor={id}
      label={EDIT_COPY.changesLabel}
      action={
        <div className="flex shrink-0 items-center gap-2">
          {changes === null ? (
            <Badge variant="outline">Too long</Badge>
          ) : changes > 0 ? (
            <Badge variant="outline">
              {changes === 1 ? "1 change" : `${changes} changes`}
            </Badge>
          ) : null}
          {disabled || value === transcript ? null : (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className={COMPOSER_FIELD_ACTION}
              onClick={onReset}
            >
              {EDIT_COPY.resetLabel}
            </Button>
          )}
        </div>
      }
    >
      <Textarea
        id={id}
        ref={textareaRef}
        rows={2}
        value={value}
        disabled={disabled}
        aria-describedby={`${hintId} ${diffId}`}
        onChange={(event) => onChange(event.target.value)}
        placeholder={disabled && !transcript.trim() ? EDIT_COPY.changesPlaceholder : undefined}
        className={COMPOSER_FIELD_INPUT}
      />
      {segments && changes ? (
        <p
          id={diffId}
          aria-label="Changes from the transcript"
          className="border-t border-border/60 pt-2 text-ui-13 leading-relaxed text-foreground [overflow-wrap:anywhere]"
        >
          {segments.map((segment, index) => {
            return (
              // biome-ignore lint/suspicious/noArrayIndexKey: segments are positional and rebuilt on every change.
              <span key={index}>
                {index > 0 ? " " : ""}
                {segment.kind === "insert" ? (
                  <ins className="rounded-sm bg-secondary px-0.5 text-secondary-foreground underline decoration-2 underline-offset-2">
                    <span className="sr-only">{segment.srLabel}</span>
                    {segment.text}
                  </ins>
                ) : segment.kind === "delete" ? (
                  <del className="text-muted-foreground line-through">
                    <span className="sr-only">{segment.srLabel}</span>
                    {segment.text}
                  </del>
                ) : (
                  segment.text
                )}
              </span>
            );
          })}
        </p>
      ) : (
        <span id={diffId} hidden={true} />
      )}
      <p
        id={hintId}
        className="min-w-0 text-ui-12 leading-normal text-muted-foreground"
      >
        {changes === null
          ? `Diff shown for up to ${EDIT_DIFF_MAX_WORDS} words.`
          : changes === 0
            ? EDIT_COPY.changesHint
            : "Underlined words are new, struck-through words are removed."}
      </p>
    </ComposerField>
  );
}
