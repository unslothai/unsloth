// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAppShellReadySignal } from "@/components/app-readiness";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useT } from "@/i18n";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { SettingsRow } from "@/features/settings/components/settings-row";
import { SettingsSection } from "@/features/settings/components/settings-section";
import { AiBrain01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link, useNavigate } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { getCharacter, isNotFound, updateCharacter } from "../api";
import {
  AssistantContextSettings,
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

export function AssistantSettingsPage({ characterId }: { characterId: string }) {
  const t = useT();
  const navigate = useNavigate();
  const character = useCharactersStore((s) => s.characters[characterId]);
  const [missing, setMissing] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [saving, setSaving] = useState(false);
  useAppShellReadySignal();

  useEffect(() => {
    let live = true;
    setLoadFailed(false);
    getCharacter(characterId)
      .then((loaded) => live && useCharactersStore.getState().upsert(loaded))
      .catch((error) => live && (isNotFound(error) ? setMissing(true) : setLoadFailed(true)));
    return () => {
      live = false;
    };
  }, [characterId, attempt]);

  // Seeded once from the loaded assistant, so a background refresh never drops an edit.
  useEffect(() => {
    if (draft || !character?.assistant) return;
    setDraft({ assistant: character.assistant, model: character.model ?? null });
  }, [character, draft]);

  const saved = useMemo(
    () =>
      character?.assistant
        ? JSON.stringify([cleanAssistant(character.assistant), character.model ?? null])
        : null,
    [character],
  );
  const dirty =
    draft !== null && saved !== JSON.stringify([cleanAssistant(draft.assistant), draft.model]);

  if (missing || loadFailed) {
    return (
      <main className="mx-auto w-full max-w-3xl px-6 pt-8 font-heading sm:px-10">
        <BackLink characterId={characterId} />
        {loadFailed ? <LoadFailed onRetry={() => setAttempt((n) => n + 1)} /> : null}
      </main>
    );
  }
  if (!character) {
    return (
      <main className="mx-auto w-full max-w-3xl px-6 pt-8 font-heading sm:px-10">
        <Skeleton className="h-9 w-64 rounded-xl" />
        <Skeleton className="mt-6 h-40 w-full rounded-[24px]" />
      </main>
    );
  }
  if (!character.assistant || !draft) {
    return (
      <main className="mx-auto w-full max-w-3xl px-6 pt-8 font-heading sm:px-10">
        <BackLink characterId={characterId} />
        <p className="mt-6 text-ui-14 text-muted-foreground">{t("characters.assistants.settingsNotAssistant")}</p>
      </main>
    );
  }

  const setAssistant = (assistant: AssistantSettings) => setDraft({ ...draft, assistant });
  const save = async () => {
    setSaving(true);
    try {
      const assistant = cleanAssistant({ ...draft.assistant, preferredModel: preferredModelOf(draft.model) });
      const updated = await updateCharacter(
        character.id,
        draft.model ? { assistant, model: draft.model } : { assistant, clear: ["model"] },
      );
      useCharactersStore.getState().upsert(updated);
      setDraft({ assistant: updated.assistant ?? assistant, model: updated.model ?? null });
      toast.success(t("characters.assistants.settingsSaved", { name: character.name }));
    } catch (error) {
      toast.error(t("characters.assistants.settingsSaveFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setSaving(false);
    }
  };
  const props = { assistant: draft.assistant, onChange: setAssistant };

  return (
    <main className="mx-auto w-full max-w-3xl px-6 pb-16 pt-8 max-sm:px-4 sm:px-10" data-testid="assistant-settings">
      <BackLink characterId={characterId} />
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
                onClick={() => setDraft({ assistant: character.assistant!, model: character.model ?? null })}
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
              icon={<HugeiconsIcon icon={AiBrain01Icon} strokeWidth={2} className="size-[calc(18px*var(--ui-space-scale,1))]" />}
              label={t("characters.assistants.preferredModel")}
              description={t("characters.assistants.preferredModelHint")}
            >
              <div className="w-64">
                <SpeakerModelEditor
                  model={speakerModelOf({ model: draft.model, assistant: draft.assistant })?.model}
                  onChange={(model) => setDraft({ ...draft, model })}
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
            <AssistantContextSettings {...props} />
          </SettingsSection>
          <SettingsSection title={t("characters.assistants.settingsSampling")}>
            <AssistantSamplingSettings {...props} />
          </SettingsSection>
          <div className="flex justify-end">
            <Button
              size="sm"
              variant="ghost"
              className="rounded-full"
              onClick={() => void navigate({ to: "/characters/$characterId/edit", params: { characterId } })}
            >
              {t("characters.actions.edit")}
            </Button>
          </div>
        </div>
      </AssistantSettingsLayout.Provider>
    </main>
  );
}

function BackLink({ characterId }: { characterId: string }) {
  const t = useT();
  return (
    <Link
      to="/characters/$characterId"
      params={{ characterId }}
      className="inline-flex items-center gap-1 text-ui-14 text-muted-foreground transition-colors hover:text-foreground"
    >
      <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={1.75} className="size-4" />
      {t("characters.assistants.title")}
    </Link>
  );
}
