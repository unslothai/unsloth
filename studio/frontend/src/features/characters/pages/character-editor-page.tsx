// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { ChipInput } from "@/components/chip-input";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { useAppShellReadySignal } from "@/components/app-readiness";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { useLoadedContextLength } from "@/hooks/use-loaded-context-length";
import { useLocale, useT } from "@/i18n";
import { formatNumber } from "@/lib/intl-cache";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import {
  AiMagicIcon,
  BookOpen01Icon,
  BubbleChatIcon,
  MaskTheater01Icon,
  Mic01Icon,
  QuillWrite02Icon,
  SourceCodeIcon,
  UserGroupIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { ClampedNumberInput } from "../components/clamped-number-input";
import { EditorCard, EditorField, EditorSection } from "../components/editor/editor-section";
import { GreetingsEditor } from "../components/editor/greetings-editor";
import { PortraitPicker } from "../components/editor/portrait-picker";
import { LorebookEditor } from "../components/editor/lorebook-editor";
import { AssistantDefaultsEditor } from "../components/editor/assistant-defaults-editor";
import { AssistantDrafter } from "../components/editor/assistant-drafter";
import { StartersEditor } from "../components/editor/starters-editor";
import { SpeakerModelEditor } from "../components/editor/speaker-model-editor";
import { preferredModelOf, speakerModelOf } from "../speaker-model";
import { VoiceEditor } from "../components/editor/voice-editor";
import { addTags, hasVoice, MAX_TAG_CHARS, permanentPromptText } from "../draft";
import { DEFAULT_NOTE_DEPTH } from "../prompt/defaults";
import { useCharacterDraft } from "../hooks/use-character-draft";
import type { Character, CharacterDraft } from "../types";
import { estimateTokenCount } from "@/lib/estimate-tokens";
import { cn } from "@/lib/utils";

const BAR_PILL =
  "flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-full px-3 py-2 text-sm font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-50";

export function CharacterEditorPage({
  characterId,
  newKind = "character",
}: {
  characterId: string | null;
  newKind?: "character" | "assistant";
}) {
  const t = useT();
  const locale = useLocale();
  const navigate = useNavigate();
  const { original, draft, set, avatar, setAvatar, previewUrl, saving, showErrors, blocker, save } =
    useCharacterDraft(characterId, newKind);
  const contextLength = useLoadedContextLength();
  useAppShellReadySignal();
  const [headerSentinel, setHeaderSentinel] = useState<HTMLDivElement | null>(null);
  const [headerStuck, setHeaderStuck] = useState(false);
  useEffect(() => {
    if (!headerSentinel) return;
    const observer = new IntersectionObserver(([entry]) => setHeaderStuck(!entry.isIntersecting));
    observer.observe(headerSentinel);
    return () => observer.disconnect();
  }, [headerSentinel]);

  if (!draft) {
    return (
      <main className="mx-auto overflow-x-clip w-full max-w-6xl px-6 pt-8 font-heading sm:px-10">
        <Skeleton className="h-9 w-56 rounded-xl" />
        <div className="mt-8 grid gap-8 md:grid-cols-[260px_1fr]">
          <Skeleton className="aspect-[2/3] w-full rounded-[24px]" />
          <Skeleton className="h-96 w-full rounded-[24px]" />
        </div>
      </main>
    );
  }

  const permanent = estimateTokenCount(permanentPromptText(draft)) ?? 0;
  const nameMissing = !draft.name.trim();
  const assistant = draft.assistant ?? null;
  const sectionScope = assistant ? "assistant" : "character";
  // Saved values count too, so clearing a field while typing does not unmount it.
  const has = (pick: (c: Character | CharacterDraft) => unknown) =>
    !assistant || Boolean((original && pick(original)) || pick(draft));
  const kept = {
    systemPrompt: has((c) => c.systemPrompt.trim()),
    postHistory: has((c) => c.postHistoryInstructions.trim()),
    note: has((c) => c.depthPrompt?.prompt.trim()),
    examples: has((c) => c.mesExample.trim()),
    lorebook: has((c) => c.characterBook?.entries.length),
    personality: has((c) => c.personality.trim() || c.scenario.trim()),
    greeting: has((c) => c.firstMes.trim() || c.alternateGreetings.length),
  };
  const promptKept = kept.systemPrompt || kept.postHistory || kept.note;
  const title = original
    ? t("characters.editor.editTitle", { name: original.name })
    : assistant
      ? t("characters.assistants.newTitle")
      : t("characters.editor.newTitle");
  const modelSection = (
    <EditorSection icon={AiMagicIcon} title={t("characters.speakerModel.section")} memory={{ scope: sectionScope, id: "model" }} defaultOpen={Boolean(assistant || speakerModelOf(draft))}>
      <SpeakerModelEditor
        model={speakerModelOf(draft)?.model}
        onChange={(model) => {
          set("model", model);
          if (assistant) set("assistant", { ...assistant, preferredModel: preferredModelOf(model) });
        }}
      />
    </EditorSection>
  );
  // No overflow-x clip on this main: WebKit draws its sticky descendants at stale offsets while scrolling (bugs.webkit.org/328074).
  return (
    <main className="mx-auto w-full max-w-6xl 4xl:max-w-7xl px-6 pb-6 pt-3 phone:pt-0 font-heading max-sm:px-4 sm:px-10 [&_[data-slot=textarea]]:rounded-lg">
      <div ref={setHeaderSentinel} aria-hidden={true} />
      {/* library-header-row: the Library's stuck shadow and wallpaper rules. */}
      <div
        data-stuck={headerStuck || undefined}
        className="library-header-row sticky top-0 z-20 -mx-4 flex flex-wrap items-center gap-3 bg-background px-4 py-3 phone:h-12 phone:gap-1 phone:py-0 phone:pl-12 transition-shadow sm:-mx-10 sm:px-10"
      >
        <Button
          variant="ghost"
          size="icon-sm"
          className="rounded-full"
          aria-label={t("characters.editor.back")}
          onClick={() => window.history.length > 1 ? window.history.back() : void navigate({ to: assistant ? "/assistants" : "/characters" })}
        >
          <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={1.75} className="size-icon" />
        </Button>
        <h1 className="min-w-0 flex-1 truncate text-ui-28 phone:text-ui-21 font-semibold tracking-[-0.025em] text-foreground">{title}</h1>
      </div>
      {original?.cardSpec && !assistant ? (
        <p className="mt-2 pl-11 text-ui-13 text-muted-foreground">
          {t("characters.editor.importedNote", { spec: original.cardSpec.replace("chara_card_", "").toUpperCase() })}
        </p>
      ) : null}

      <div className="mt-7 grid gap-8 md:grid-cols-[260px_minmax(0,1fr)] lg:gap-12">
        <aside className="flex flex-col gap-5 md:sticky md:top-[calc(5.25rem*var(--ui-space-scale,1))] md:self-start">
          <PortraitPicker
            original={original}
            name={draft.name}
            emoji={assistant?.emoji}
            avatar={avatar}
            previewUrl={previewUrl}
            onChange={setAvatar}
          />
          <EditorField label={t("characters.editor.name")} htmlFor="character-name" error={showErrors && nameMissing ? t("characters.editor.nameRequired") : undefined}>
            <Input
              id="character-name"
              value={draft.name}
              maxLength={200}
              autoFocus={!characterId}
              placeholder={assistant ? t("characters.assistants.namePlaceholder") : t("characters.editor.namePlaceholder")}
              aria-invalid={showErrors && nameMissing}
              onChange={(event) => set("name", event.target.value)}
            />
          </EditorField>
          <EditorField label={t("characters.editor.tags")}>
            <ChipInput
              values={draft.tags}
              onAdd={(value) => set("tags", addTags(draft.tags, value))}
              onRemove={(index) => set("tags", draft.tags.filter((_, i) => i !== index))}
              placeholder={t("characters.editor.tagsPlaceholder")}
              maxLength={MAX_TAG_CHARS}
              ariaLabel={t("characters.editor.tags")}
              removeLabel={(tag) => t("characters.editor.removeTag", { tag })}
            />
          </EditorField>
          {assistant ? (
            <EditorField label={t("characters.assistants.emoji")} htmlFor="assistant-emoji" hint={t("characters.assistants.emojiHint")}>
              <Input
                id="assistant-emoji"
                value={assistant.emoji}
                maxLength={16}
                placeholder="🧑‍🏫 / AB"
                className="w-24 text-center text-ui-18"
                onChange={(event) => set("assistant", { ...assistant, emoji: event.target.value })}
              />
            </EditorField>
          ) : null}
          <label className="flex items-start justify-between gap-3 text-ui-14 font-semibold text-foreground">
            <span className="flex flex-col gap-0.5">
              {t("characters.assistants.toggle")}
              <span className="text-ui-13 font-normal text-muted-foreground">{t("characters.assistants.toggleHint")}</span>
            </span>
            <Switch
              checked={Boolean(assistant)}
              data-testid="assistant-toggle"
              onCheckedChange={(on) => set("assistant", on ? { emoji: "", starters: [] } : null)}
            />
          </label>
        </aside>

        <div className="flex min-w-0 flex-col gap-6">
          {assistant && !original ? (
            <AssistantDrafter
              onDraft={(next) => {
                if (next.name) set("name", next.name);
                set("description", next.instructions);
                if (next.summary) set("creatorNotes", next.summary);
                set("assistant", {
                  ...assistant,
                  emoji: next.emoji || assistant.emoji,
                  starters: next.starters.length ? next.starters : assistant.starters,
                });
              }}
            />
          ) : null}
          <EditorCard>
            <EditorField
              label={assistant ? t("characters.assistants.instructions") : t("characters.editor.description")}
              htmlFor="character-description"
              hint={assistant ? t("characters.assistants.instructionsHint") : t("characters.editor.descriptionHint")}
            >
              <Textarea
                id="character-description"
                value={draft.description}
                placeholder={assistant ? t("characters.assistants.instructionsPlaceholder") : t("characters.editor.descriptionPlaceholder")}
                className="max-h-[55vh] min-h-40 font-sans text-ui-15 leading-relaxed"
                onChange={(event) => set("description", event.target.value)}
              />
            </EditorField>
            <p className="text-ui-12 text-muted-foreground">
              {assistant ? t("characters.assistants.macrosHint") : t("characters.editor.macrosHint")}
            </p>
          </EditorCard>

          {assistant ? modelSection : null}

          {assistant ? (
            <EditorCard>
              <EditorField label={t("characters.assistants.summary")} htmlFor="assistant-summary" hint={t("characters.assistants.summaryHint")}>
                <Input
                  id="assistant-summary"
                  value={draft.creatorNotes}
                  maxLength={300}
                  placeholder={t("characters.assistants.summaryPlaceholder")}
                  onChange={(event) => set("creatorNotes", event.target.value)}
                />
              </EditorField>
              <EditorField label={t("characters.assistants.starters")} hint={t("characters.assistants.startersHint")}>
                <StartersEditor starters={assistant.starters} onChange={(starters) => set("assistant", { ...assistant, starters })} />
              </EditorField>
            </EditorCard>
          ) : null}

          {kept.greeting ? (
            <GreetingsEditor
              firstMes={draft.firstMes}
              alternates={draft.alternateGreetings}
              onFirstMes={(text) => set("firstMes", text)}
              onAlternates={(alternates) => set("alternateGreetings", alternates)}
              assistant={Boolean(assistant)}
            />
          ) : null}

          {assistant ? (
            <EditorSection
              icon={Settings01Icon}
              title={t("characters.assistants.defaults")} memory={{ scope: sectionScope, id: "defaults" }}
              defaultOpen={true}
            >
              <AssistantDefaultsEditor assistant={assistant} name={draft.name} onChange={(next) => set("assistant", next)} />
            </EditorSection>
          ) : null}

          <EditorSection icon={Mic01Icon} title={t("characters.voice.section")} memory={{ scope: sectionScope, id: "voice" }} defaultOpen={hasVoice(draft.voice)}>
            <VoiceEditor
              voice={draft.voice}
              name={draft.name}
              greeting={draft.firstMes}
              onChange={(voice) => set("voice", voice)}
            />
          </EditorSection>

          {assistant ? null : modelSection}

          {promptKept || kept.examples || kept.lorebook || kept.personality ? (
            <h2 className="mt-2 px-1 text-ui-13 font-semibold uppercase tracking-[0.06em] text-muted-foreground">
              {t("characters.editor.advanced")}
            </h2>
          ) : null}

          {kept.personality ? (
          <EditorSection icon={MaskTheater01Icon} title={t("characters.editor.personalitySection")} memory={{ scope: sectionScope, id: "personality" }} defaultOpen={Boolean(draft.personality || draft.scenario)}>
            <EditorField label={t("characters.editor.personality")} htmlFor="character-personality" hint={t("characters.editor.personalityHint")}>
              <Textarea id="character-personality" value={draft.personality} className="max-h-72 min-h-20 font-sans" onChange={(event) => set("personality", event.target.value)} />
            </EditorField>
            <EditorField label={t("characters.editor.scenario")} htmlFor="character-scenario" hint={t("characters.editor.scenarioHint")}>
              <Textarea id="character-scenario" value={draft.scenario} className="max-h-72 min-h-20 font-sans" onChange={(event) => set("scenario", event.target.value)} />
            </EditorField>
          </EditorSection>
          ) : null}

          {kept.examples ? (
          <EditorSection icon={BubbleChatIcon} title={t("characters.editor.examplesSection")} memory={{ scope: sectionScope, id: "examples" }} defaultOpen={Boolean(draft.mesExample.trim())}>
            <EditorField label={t("characters.editor.examplesSection")} htmlFor="character-examples" hint={t("characters.editor.examplesHint")} hideLabel={true}>
              <Textarea
                id="character-examples"
                value={draft.mesExample}
                placeholder={"<START>\n{{user}}: ...\n{{char}}: ..."}
                className="max-h-[55vh] min-h-28 font-mono text-ui-11 md:text-ui-11 placeholder:text-ui-11"
                onChange={(event) => set("mesExample", event.target.value)}
              />
            </EditorField>
          </EditorSection>
          ) : null}

          {promptKept ? (
          <EditorSection
            icon={SourceCodeIcon} title={t("characters.editor.promptSection")} memory={{ scope: sectionScope, id: "prompt" }}
            defaultOpen={Boolean(draft.systemPrompt || draft.postHistoryInstructions || draft.depthPrompt?.prompt)}
          >
            {kept.systemPrompt ? (
            <EditorField label={t("characters.editor.systemPrompt")} htmlFor="character-system-prompt" hint={t("characters.editor.systemPromptHint")}>
              <Textarea id="character-system-prompt" value={draft.systemPrompt} className="max-h-72 min-h-20 font-sans" onChange={(event) => set("systemPrompt", event.target.value)} />
            </EditorField>
            ) : null}
            {kept.postHistory ? (
            <EditorField label={t("characters.editor.postHistory")} htmlFor="character-post-history" hint={t("characters.editor.postHistoryHint")}>
              <Textarea
                id="character-post-history"
                value={draft.postHistoryInstructions}
                className="max-h-72 min-h-16 font-sans"
                onChange={(event) => set("postHistoryInstructions", event.target.value)}
              />
            </EditorField>
            ) : null}
            {kept.note ? (
            <EditorField label={t("characters.editor.characterNote")} htmlFor="character-note" hint={t("characters.editor.characterNoteHint")}>
              <div className="flex flex-col gap-2 sm:flex-row sm:items-start">
                <Textarea
                  id="character-note"
                  value={draft.depthPrompt?.prompt ?? ""}
                  className="max-h-60 min-h-16 flex-1 font-sans"
                  onChange={(event) =>
                    set("depthPrompt", { prompt: event.target.value, depth: draft.depthPrompt?.depth ?? DEFAULT_NOTE_DEPTH, role: draft.depthPrompt?.role ?? "system" })
                  }
                />
                <label className="flex shrink-0 flex-col gap-1 text-ui-12 text-muted-foreground" title={t("characters.editor.depthHint")}>
                  {t("characters.editor.depth")}
                  <ClampedNumberInput
                    min={0}
                    max={100}
                    value={draft.depthPrompt?.depth ?? DEFAULT_NOTE_DEPTH}
                    className="h-9 w-20"
                    onChange={(depth) =>
                      set("depthPrompt", { prompt: draft.depthPrompt?.prompt ?? "", depth, role: draft.depthPrompt?.role ?? "system" })
                    }
                  />
                </label>
              </div>
            </EditorField>
            ) : null}
          </EditorSection>
          ) : null}

          {kept.lorebook ? (
          <EditorSection icon={BookOpen01Icon} title={t("characters.editor.lorebookSection")} memory={{ scope: sectionScope, id: "lorebook" }} defaultOpen={Boolean(draft.characterBook?.entries.length)}
            badge={draft.characterBook?.entries.length
              ? draft.characterBook.entries.length === 1
                ? t("characters.lorebook.entriesOne")
                : t("characters.lorebook.entriesMany", { count: draft.characterBook.entries.length })
              : undefined}
          >
            <LorebookEditor book={draft.characterBook} onChange={(book) => set("characterBook", book)} />
          </EditorSection>
          ) : null}

          {assistant ? null : (
          <EditorSection icon={UserGroupIcon} title={t("characters.editor.groupSection")} memory={{ scope: sectionScope, id: "group" }}>
            <EditorField label={t("characters.editor.talkativeness")} hint={t("characters.editor.talkativenessHint")}>
              <div className="flex items-center gap-3">
                <span className="text-ui-12 text-muted-foreground">{t("characters.editor.quiet")}</span>
                <Slider
                  value={[draft.talkativeness]}
                  min={0}
                  max={1}
                  step={0.05}
                  className="flex-1"
                  aria-label={t("characters.editor.talkativeness")}
                  onValueChange={([value]) => set("talkativeness", value)}
                />
                <span className="text-ui-12 text-muted-foreground">{t("characters.editor.chatty")}</span>
              </div>
            </EditorField>
          </EditorSection>
          )}

          {assistant ? null : (
          <EditorSection
            icon={QuillWrite02Icon}
            title={t("characters.editor.creatorSection")} memory={{ scope: sectionScope, id: "creator" }}
            defaultOpen={Boolean(draft.creatorNotes || draft.creator)}
          >
            <EditorField label={t("characters.editor.creator")} htmlFor="character-creator">
              <Input id="character-creator" value={draft.creator} maxLength={200} onChange={(event) => set("creator", event.target.value)} />
            </EditorField>
            <EditorField label={t("characters.editor.creatorNotes")} htmlFor="character-creator-notes" hint={t("characters.editor.creatorNotesHint")}>
              <Textarea id="character-creator-notes" value={draft.creatorNotes} className="max-h-72 min-h-20 font-sans" onChange={(event) => set("creatorNotes", event.target.value)} />
            </EditorField>
          </EditorSection>
          )}
        </div>
      </div>

      <div data-floating-bar={true} className="pointer-events-none sticky bottom-2 z-30 mt-10 flex justify-center">
        <div data-testid="editor-save-bar" className="glass-card pointer-events-auto flex w-max max-w-full items-center gap-2 rounded-full bg-sidebar py-2 pl-6 pr-2 has-[>span:empty]:pl-2 text-sidebar-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] dark:shadow-[0_8px_28px_-6px_var(--background)]">
          <span className="mr-4 min-w-0 truncate text-sm font-medium empty:hidden" data-testid="editor-token-estimate">
            {permanent > 0 ? t("characters.editor.tokens", { count: formatNumber(permanent, locale, {}) }) : null}
            {permanent > 0 && contextLength
              ? ` · ${t("characters.editor.tokensOfContext", { percent: Math.max(1, Math.round((permanent / contextLength) * 100)) })}`
              : ""}
          </span>
          <button type="button" className={cn(BAR_PILL, "btn-fill transition-colors")} disabled={saving} onClick={() => void save(true)}>
            {t("characters.editor.saveAndChat")}
          </button>
          <button
            type="button"
            className={cn(BAR_PILL, "bg-action px-4 text-background transition-opacity hover:opacity-85")}
            disabled={saving}
            onClick={() => void save(false)}
          >
            {saving ? t("common.saving") : t("common.save")}
          </button>
        </div>
      </div>

      <ConfirmDestructiveDialog
        open={blocker.status === "blocked"}
        title={t("characters.editor.unsavedTitle")}
        description={t("characters.editor.unsavedBody", { name: draft.name.trim() || t("characters.editor.newTitle") })}
        confirmLabel={t("characters.editor.discard")}
        cancelLabel={t("characters.editor.keepEditing")}
        onOpenChange={(open) => !open && blocker.reset?.()}
        onConfirm={() => blocker.proceed?.()}
      />
    </main>
  );
}
