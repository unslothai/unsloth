// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import { useRef, useState } from "react";
import { validateChatTemplate } from "../api/templates";
import {
  MAX_CHAT_TEMPLATE_BYTES,
  chatTemplateByteLength,
  isChatTemplateWithinLimit,
} from "../model-config/per-model-config";

interface ChatTemplateEditorDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  value: string | null;
  defaultTemplate: string | null;
  defaultLoading: boolean;
  defaultError?: string | null;
  onSave: (override: string | null) => void;
  readOnly?: boolean;
  description?: string;
}

export function ChatTemplateEditorDialog({
  open,
  onOpenChange,
  value,
  defaultTemplate,
  defaultLoading,
  defaultError = null,
  onSave,
  readOnly = false,
  description,
}: ChatTemplateEditorDialogProps) {
  const t = useT();
  const [draft, setDraft] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [validating, setValidating] = useState(false);
  // Bumped on close so an in-flight validation cannot apply a dismissed template.
  const validationToken = useRef(0);
  const renderedDraft = draft ?? value ?? defaultTemplate ?? "";

  const byteLength = chatTemplateByteLength(renderedDraft);
  const overLimit = !isChatTemplateWithinLimit(renderedDraft);
  const matchesDefault =
    defaultTemplate != null && renderedDraft === defaultTemplate;

  const handleClose = () => {
    validationToken.current += 1;
    setDraft(null);
    setError(null);
    setValidating(false);
    onOpenChange(false);
  };

  const handleSave = async () => {
    if (renderedDraft.trim().length === 0 || matchesDefault) {
      onSave(null);
      handleClose();
      return;
    }
    if (overLimit) {
      setError(t("modelConfigPage.chatTemplateEditor.tooLarge"));
      return;
    }
    setValidating(true);
    const token = validationToken.current;
    try {
      const result = await validateChatTemplate(renderedDraft);
      if (token !== validationToken.current) {
        return;
      }
      if (!result.valid) {
        setError(result.error ?? t("modelConfigPage.chatTemplateEditor.invalid"));
        return;
      }
      onSave(renderedDraft);
      handleClose();
    } catch {
      if (token === validationToken.current) {
        setError(t("modelConfigPage.chatTemplateEditor.validateFailed"));
      }
    } finally {
      if (token === validationToken.current) {
        setValidating(false);
      }
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (nextOpen) {
          onOpenChange(true);
          return;
        }
        handleClose();
      }}
    >
      <DialogContent className="corner-squircle dialog-soft-surface sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>
            {readOnly ? t("modelConfigPage.chatTemplateEditor.viewTitle") : t("modelConfigPage.chatTemplateEditor.editTitle")}
          </DialogTitle>
          <DialogDescription>
            {readOnly
              ? t("modelConfigPage.chatTemplateEditor.viewDescription")
              : (description ?? t("modelConfigPage.chatTemplateEditor.editDescription"))}
          </DialogDescription>
        </DialogHeader>
        <div className="corner-squircle overflow-hidden rounded-xl">
          <Textarea
            value={renderedDraft}
            onChange={(event) => {
              if (readOnly) return;
              setDraft(event.target.value);
              setError(null);
            }}
            readOnly={readOnly}
            className="min-h-[min(calc(20rem*var(--ui-space-scale,1)),50dvh)] max-h-[50dvh] overflow-y-auto rounded-none border-0 font-mono text-xs leading-5 focus-visible:ring-0"
            rows={14}
            spellCheck={false}
            placeholder={defaultLoading ? t("modelConfigPage.chatTemplateEditor.loadingDefault") : ""}
          />
        </div>
        {readOnly ? null : (
          <div className="flex items-center justify-between gap-3 px-0.5 text-ui-11">
            <span
              className={overLimit ? "text-amber-500" : "text-muted-foreground"}
            >
              {t("modelConfigPage.chatTemplateEditor.bytes", {
                count: byteLength.toLocaleString(),
                max: MAX_CHAT_TEMPLATE_BYTES.toLocaleString(),
              })}
            </span>
            {error ?? defaultError ? (
              <span
                className="truncate text-red-500"
                title={error ?? defaultError ?? undefined}
              >
                {error ?? defaultError}
              </span>
            ) : null}
          </div>
        )}
        <DialogFooter className="flex-wrap gap-2 sm:justify-between">
          {readOnly ? (
            <div className="flex w-full justify-end">
              <Button type="button" onClick={handleClose}>
                {t("common.close")}
              </Button>
            </div>
          ) : (
            <>
              <Button
                type="button"
                variant="outline"
                onClick={() => setDraft(defaultTemplate ?? "")}
                disabled={
                  defaultLoading || renderedDraft === (defaultTemplate ?? "")
                }
              >
                {defaultLoading ? (
                  <Spinner className="size-3.5" />
                ) : (
                  t("modelConfigPage.chatTemplateEditor.resetToDefault")
                )}
              </Button>
              <div className="flex gap-2">
                <Button type="button" variant="ghost" onClick={handleClose}>
                  {t("common.cancel")}
                </Button>
                <Button
                  type="button"
                  onClick={handleSave}
                  disabled={validating || overLimit}
                >
                  {validating ? t("modelConfigPage.chatTemplateEditor.validating") : t("common.save")}
                </Button>
              </div>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
