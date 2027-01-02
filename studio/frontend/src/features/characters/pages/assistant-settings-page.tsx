// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAppShellReadySignal } from "@/components/app-readiness";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useT } from "@/i18n";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { SettingsRow } from "@/features/settings/components/settings-row";
import { SettingsSection } from "@/features/settings/components/settings-section";
import { DashboardCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link, useBlocker } from "@tanstack/react-router";
import { useEffect, useMemo, useRef, useState } from "react";
import { getCharacter, isNotFound, updateCharacter } from "../api";
import {
  AssistantContextSettings,
  ASSISTANT_ROW_ICON,
  AssistantSamplingSettings,
  AssistantSettingsLayout,
  AssistantToolSettings,
  ThinkingPicker,
} from "../components/editor/assistant-defaults-editor";
import { SpeakerModelEditor } from "../components/editor/speaker-model-editor";
import { LoadFailed } from "../components/load-failed";
import { cleanAssistant } from "../draft";
import { preferredModelOf, speakerModelOf } from "../speaker-model";
import { useCharactersStore } from "../store";
import type { AssistantSettings, CharacterModel } from "../types";

interface Draft {
  assistant: AssistantSettings;
  model: CharacterModel | null;
}

const valueOf = (draft: Draft) => JSON.stringify([cleanAssistant(draft.assistant), draft.model]);

export function AssistantSettingsPage({ characterId }: { characterId: string }) {
  const t = useT();
  const character = useCharactersStore((s) => s.characters[characterId]);
  const [missing, setMissing] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [fresh, setFresh] = useState(false);
  const [saving, setSaving] = useState(false);
  // The values as they were loaded, or as a running save sent them: leaving loses neither.
  const settled = useRef<string | null>(null);
  const settle = (next: Draft) => {
    settled.current = valueOf(next);
    setDraft(next);
  };
  useAppShellReadySignal();

  useEffect(() => {
    let live = true;
    setLoadFailed(false);
    getCharacter(characterId)
      .then((loaded) => {
        if (!live) return;
        useCharactersStore.getState().upsert(loaded);
        setFresh(true);
      })
      .catch((error) => live && (isNotFound(error) ? setMissing(true) : setLoadFailed(true)));
    return () => {
      live = false;
    };
  }, [characterId, attempt]);

  // Seeded once from the fetched copy, so a later refresh never drops an edit.
  useEffect(() => {
    if (draft || !fresh || !character?.assistant) return;
    settle({ assistant: character.assistant, model: character.model ?? null });
  }, [character, draft, fresh]);

  const saved = useMemo(
    () =>
      character?.assistant
        ? valueOf({ assistant: character.assistant, model: character.model ?? null })
        : null,
    [character],
  );
  const shown = draft && valueOf(draft);
  const dirty = shown !== null && saved !== null && saved !== shown;
  // While a save runs, `saved` is about to be replaced by what it sent.
  const unsaved = () => (dirty || (saving && saved !== null)) && shown !== settled.current;
  const blocker = useBlocker({
    shouldBlockFn: unsaved,
    enableBeforeUnload: () => saving || unsaved(),
    withResolver: true,
  });

  if (missing || loadFailed) {
    return (
      <main className="mx-auto w-full max-w-3xl px-6 pt-8 phone:pt-1.5 font-heading max-sm:px-4 sm:px-10">
        <BackLink characterId={characterId} />
        {loadFailed ? <LoadFailed onRetry={() => setAttempt((n) => n + 1)} /> : null}
      </main>
    );
  }
  if (!character || (!draft && !fresh)) {
    return (
      <main className="mx-auto w-full max-w-3xl px-6 pt-8 phone:pt-14 font-heading max-sm:px-4 sm:px-10">
        <Skeleton className="h-9 w-64 rounded-xl" />
        <Skeleton className="mt-6 h-40 w-full rounded-[24px]" />
      </main>
    );
  }
  if (!character.assistant || !draft) {
    return (
      <main className="mx-auto w-full max-w-3xl px-6 pt-8 phone:pt-1.5 font-heading max-sm:px-4 sm:px-10">
        <BackLink characterId={characterId} />
        <p className="mt-6 text-ui-14 text-muted-foreground">{t("characters.assistants.settingsNotAssistant")}</p>
      </main>
    );
  }

  const setAssistant = (assistant: AssistantSettings) => setDraft({ ...draft, assistant });
  const save = async () => {
    setSaving(true);
    const sent = valueOf(draft);
    settled.current = sent;
    try {
      const assistant = cleanAssistant(draft.assistant);
      const updated = await updateCharacter(
        character.id,
        draft.model ? { assistant, model: draft.model } : { assistant, clear: ["model"] },
      );
      useCharactersStore.getState().upsert(updated);
      const next = { assistant: updated.assistant ?? assistant, model: updated.model ?? null };
      settled.current = valueOf(next);
      setDraft((current) => (current && valueOf(current) === sent ? next : current));
      toast.success(t("characters.assistants.settingsSaved", { name: character.name }));
    } catch (error) {
      settled.current = null;
      toast.error(t("characters.assistants.settingsSaveFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setSaving(false);
    }
  };
  const props = { assistant: draft.assistant, onChange: setAssistant };

  return (
    <main className="mx-auto w-full max-w-3xl page-top px-6 pb-16 max-sm:px-4 sm:px-10" data-testid="assistant-settings">
      <BackLink characterId={characterId} phoneTitle={t("characters.assistants.settingsTitle", { name: character.name })} />
      <AssistantSettingsLayout.Provider value="settings">
        <div className="settings-page mt-5">
          <header className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex min-w-0 flex-1 flex-col gap-1">
              <h1 className="min-w-0 text-xl font-semibold font-heading">
                {t("characters.assistants.settingsTitle", { name: character.name })}
              </h1>
              <p className="text-sm text-muted-foreground">{t("characters.assistants.settingsHint")}</p>
            </div>
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="outline"
                className="rounded-full"
                disabled={saving || !dirty}
                onClick={() => settle({ assistant: character.assistant!, model: character.model ?? null })}
              >
                {t("common.cancel")}
              </Button>
              <Button size="sm" variant="primary" className="rounded-full" disabled={saving || !dirty} onClick={() => void save()}>
                {saving ? t("common.saving") : t("common.save")}
              </Button>
            </div>
          </header>

          <SettingsSection title={t("characters.assistants.settingsModel")}>
            <SettingsRow
              icon={<HugeiconsIcon icon={DashboardCircleIcon} strokeWidth={2} className={ASSISTANT_ROW_ICON} />}
              label={t("characters.assistants.preferredModel")}
              description={t("characters.assistants.preferredModelHint")}
            >
              <div className="w-64">
                <SpeakerModelEditor
                  model={speakerModelOf({ model: draft.model, assistant: draft.assistant })?.model}
                  onChange={(model) =>
                    setDraft({ model, assistant: { ...draft.assistant, preferredModel: preferredModelOf(model) } })
                  }
                  showHint={false}
                />
              </div>
            </SettingsRow>
            <ThinkingPicker {...props} />
          </SettingsSection>
          <SettingsSection title={t("characters.assistants.settingsTools")}>
            <AssistantToolSettings {...props} />
          </SettingsSection>
          <SettingsSection title={t("characters.assistants.settingsContext")}>
            <AssistantContextSettings {...props} name={character.name} />
          </SettingsSection>
          <SettingsSection title={t("characters.assistants.settingsSampling")}>
            <AssistantSamplingSettings {...props} />
          </SettingsSection>
        </div>
      </AssistantSettingsLayout.Provider>
      <ConfirmDestructiveDialog
        open={blocker.status === "blocked"}
        title={t("characters.editor.unsavedTitle")}
        description={t("characters.editor.unsavedBody", { name: character.name })}
        confirmLabel={t("characters.editor.discard")}
        cancelLabel={t("characters.editor.keepEditing")}
        onOpenChange={(open) => !open && blocker.reset?.()}
        onConfirm={() => blocker.proceed?.()}
      />
    </main>
  );
}

function BackLink({ characterId, phoneTitle }: { characterId: string; phoneTitle?: string }) {
  const t = useT();
  return (
    <Link
      to="/characters/$characterId"
      params={{ characterId }}
      data-phone-title={phoneTitle}
      className="inline-flex items-center gap-1 phone:ml-9 phone:h-9 text-ui-14 text-muted-foreground transition-colors hover:text-foreground"
    >
      <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={1.75} className="size-4" />
      {t("characters.assistants.title")}
    </Link>
  );
}
