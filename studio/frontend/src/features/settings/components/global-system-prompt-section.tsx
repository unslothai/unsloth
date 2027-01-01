// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import {
  getPromptVariablesError,
  refreshContextUsage,
  SystemPromptEditorDialog,
  type SystemPromptEditorValue,
  useGlobalSystemPromptStore,
} from "@/features/chat";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useId, useState } from "react";
import { refreshGlobalPrompt, saveGlobalPrompt } from "../hooks/use-device-settings-sync";
import { usePersonalizationDraftsStore } from "../stores/personalization-drafts-store";
import { SettingsSection } from "./settings-section";

const setDrafts = usePersonalizationDraftsStore.setState;
const discardDrafts = () =>
  setDrafts({
    systemPrompt: null,
    systemPromptEditor: null,
    promptBase: null,
    promptConflict: false,
  });

const showOnMount = (element: HTMLElement | null) =>
  element?.scrollIntoView({ block: "nearest" });

export function GlobalSystemPromptSection() {
  const t = useT();
  const editorId = useId();
  const [editorOpen, setEditorOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    void refreshGlobalPrompt().catch(() => undefined);
  }, []);
  // null while unedited, so a save from the dialog or another window shows here.
  const draft = usePersonalizationDraftsStore((state) => state.systemPrompt);
  const editorDraft = usePersonalizationDraftsStore(
    (state) => state.systemPromptEditor,
  );
  const systemPrompt = useGlobalSystemPromptStore(
    (state) => state.systemPrompt,
  );
  const savedVariables = useGlobalSystemPromptStore(
    (state) => state.systemVariables,
  );
  const base = usePersonalizationDraftsStore((state) => state.promptBase);
  const inFlight = usePersonalizationDraftsStore((state) => state.promptSaving);
  const refused = usePersonalizationDraftsStore((state) => state.promptConflict);
  const text = editorDraft?.systemPrompt ?? draft ?? systemPrompt;
  const systemVariables = editorDraft?.systemVariables ?? savedVariables;
  const promptEdited = text !== systemPrompt;
  const variablesDirty = systemVariables !== savedVariables;
  const dirty = promptEdited || variablesDirty;
  const editBase = (opened = { systemPrompt, systemVariables: savedVariables }) => ({
    systemPrompt: promptEdited && base ? base.systemPrompt :
      draft !== null || editorDraft?.systemPrompt !== undefined ? systemPrompt : opened.systemPrompt,
    systemVariables: variablesDirty && base ? base.systemVariables :
      editorDraft?.systemVariables !== undefined ? savedVariables : opened.systemVariables,
  });
  const original = editBase();

  const save = async (input: SystemPromptEditorValue) => {
    const changes = {
      ...(promptEdited && { systemPrompt: input.systemPrompt }),
      ...(variablesDirty && { systemVariables: input.systemVariables }),
    };
    const value = { ...original, ...changes };
    if (variablesDirty && getPromptVariablesError(value.systemVariables)) {
      setEditorOpen(true);
      return;
    }
    const submitted = usePersonalizationDraftsStore.getState();
    if (submitted.promptSaving) return;
    setDrafts({ promptSaving: value });
    setSaving(true);
    try {
      const conflict = await saveGlobalPrompt(changes, original);
      const current = usePersonalizationDraftsStore.getState();
      if (current.promptSaving !== value) return;
      void refreshContextUsage({ invalidate: true });
      if (
        submitted.systemPrompt !== current.systemPrompt ||
        submitted.systemPromptEditor !== current.systemPromptEditor
      ) {
        const pending = current.promptBase;
        if (!conflict && pending) {
          setDrafts({ promptBase: {
            systemPrompt: pending.systemPrompt === original.systemPrompt ? value.systemPrompt : pending.systemPrompt,
            systemVariables: pending.systemVariables === original.systemVariables ? value.systemVariables : pending.systemVariables,
          } });
        }
        return;
      }
      if (conflict) {
        setDrafts({ promptBase: conflict, promptConflict: true });
        if (editorOpen) {
          setEditorOpen(false);
          throw new Error(t("settings.chat.memory.changedElsewhere"));
        }
        return;
      }
      discardDrafts();
    } catch (error) {
      if (editorOpen) throw error;
      toast.error(error instanceof Error ? error.message : String(error));
    } finally {
      if (usePersonalizationDraftsStore.getState().promptSaving === value)
        setDrafts({ promptSaving: null });
      setSaving(false);
    }
  };

  return (
    <SettingsSection
      title={t("settings.chat.globalSystemPrompt.label")}
      description={t("settings.chat.globalSystemPrompt.description")}
    >
      <div className="flex flex-col gap-2 pb-3">
        <label htmlFor={editorId} className="sr-only">
          {t("settings.chat.globalSystemPrompt.dialogTitle")}
        </label>
        <Textarea
          id={editorId}
          fieldSizing="fixed"
          rows={6}
          className="max-h-[calc(320px*var(--ui-space-scale,1))] resize-y font-mono text-xs md:text-xs"
          placeholder={t("settings.chat.globalSystemPrompt.placeholder")}
          value={text}
          disabled={saving}
          onChange={(event) => {
            const { value } = event.target;
            const unchanged = value === systemPrompt && !inFlight;
            if (unchanged && !variablesDirty) {
              discardDrafts();
              return;
            }
            setDrafts({
              promptBase: original,
              systemPrompt: unchanged ? null : value,
              systemPromptEditor: variablesDirty
                ? { systemVariables }
                : null,
            });
          }}
        />
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <span className="min-w-0 flex-1 basis-48 text-xs text-muted-foreground">
            {t("settings.chat.globalSystemPrompt.helperText")}
          </span>
          <div className="ml-auto flex items-center gap-3">
            {dirty && (
              <Button variant="ghost" disabled={saving} onClick={discardDrafts}>
                {t("common.cancel")}
              </Button>
            )}
            <Button variant="outline" disabled={saving} onClick={() => setEditorOpen(true)}>
              {t("settings.chat.globalSystemPrompt.edit")}
            </Button>
            <Button
              variant="outline"
              disabled={!dirty || !!inFlight}
              onClick={() => save({ systemPrompt: text, systemVariables })}
            >
              {t("common.save")}
            </Button>
          </div>
        </div>
        {refused && dirty && (
          <div ref={showOnMount} className="flex flex-col gap-2">
            <span role="alert" className="text-xs text-destructive">
              {t("settings.chat.memory.changedElsewhere")}
            </span>
            <Textarea
              readOnly
              aria-label={t("settings.chat.memory.savedText")}
              value={[systemPrompt, savedVariables].filter(Boolean).join("\n\n")}
            />
          </div>
        )}
      </div>
      <SystemPromptEditorDialog
        open={editorOpen}
        onOpenChange={(open) => {
          const kept = usePersonalizationDraftsStore.getState().systemPromptEditor;
          if (!open && !inFlight && kept?.systemPrompt === systemPrompt) {
            setDrafts({
              systemPrompt: null,
              systemPromptEditor: variablesDirty ? { systemVariables } : null,
            });
          }
          setEditorOpen(open);
        }}
        saveDisabled={!!inFlight}
        systemPrompt={inFlight?.systemPrompt ?? systemPrompt}
        systemVariables={inFlight?.systemVariables ?? savedVariables}
        draft={{ systemPrompt: text, systemVariables }}
        onDraftChange={(next) => {
          if (!next) return;
          setDrafts({
            promptBase: editBase(next.over),
            systemPromptEditor: {
              systemPrompt: next.systemPrompt ?? (draft !== null || editorDraft?.systemPrompt !== undefined
                ? next.over?.systemPrompt ?? systemPrompt : undefined),
              systemVariables: next.systemVariables ?? (editorDraft?.systemVariables !== undefined
                ? next.over?.systemVariables ?? savedVariables : undefined),
            },
          });
        }}
        onDiscard={() => draft === null ? discardDrafts() : setDrafts({ systemPromptEditor: null })}
        onSave={save}
        title={t("settings.chat.globalSystemPrompt.dialogTitle")}
        description={t("settings.chat.globalSystemPrompt.dialogDescription")}
        helperText={t("settings.chat.globalSystemPrompt.helperText")}
      />
    </SettingsSection>
  );
}
