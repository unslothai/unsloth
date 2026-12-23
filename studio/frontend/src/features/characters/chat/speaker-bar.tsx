// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { errorMessage } from "@/lib/error-message";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { isExternalModelId } from "@/features/chat/external-providers";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { COMPOSER_INPUT_SELECTOR, triggerShortcut } from "@/features/settings/hooks/use-shortcut";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { ArrowDataTransferHorizontalIcon, BubbleChatQuestionIcon, PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { chatModelIsResident, chatModelLoadedTarget } from "@/features/chat/components/chat-model-notice-switch";
import { modelLabel } from "../assistant-model";
import { speakerModelOf } from "../speaker-model";
import { PlayIcon } from "@/lib/play-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { useEffect, useRef, useState } from "react";
import { Portrait } from "../components/portrait";
import { roleplayMetaOf } from "../meta";
import { shortName } from "../prompt/speakers";
import { writeMyReply } from "./write-my-reply";
import { useAskToReply } from "./ask-bridge";
import { useCharacterPreferences } from "../preferences-store";
import { useAssistantPreferences } from "../assistant-preferences-store";
import { useCharacterChat } from "./character-chat-context";

// A foreground wash, not a theme fill, so the chips read on the plain, glass and wallpaper composers alike.
const CHIP =
  "flex h-8 shrink-0 cursor-pointer items-center gap-1.5 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] py-0.5 text-ui-13 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-60";

/** Inside the empty composer of a character chat: who replies next, and a draft of your own reply. */
export function CharacterSpeakerBar() {
  const t = useT();
  const aui = useAui();
  const thread = useCharacterChat();
  const threadId = thread?.threadId ?? null;
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const variant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const loadedModels = useChatRuntimeStore((s) => s.loadedModels);
  // Every composer mounts this bar; in an ordinary chat its selectors do no work per token.
  const active = thread !== null;
  const running = useAuiState(({ thread: state }) => active && state.isRunning);
  const runningSpeakerId = useAuiState(({ thread: state }) => {
    if (!active) return null;
    const last = state.messages[state.messages.length - 1];
    if (!state.isRunning || last?.role !== "assistant") return null;
    const meta = roleplayMetaOf(last);
    return meta?.kind === "reply" ? meta.speakerId : null;
  });
  const suggestions = useCharacterPreferences((s) => s.replySuggestions);
  const showStarters = useAssistantPreferences((s) => s.starters);
  const showModelHint = useAssistantPreferences((s) => s.modelHint);
  const started = useAuiState(({ thread: state }) =>
    active && state.messages.some((m) => m.role === "user" && roleplayMetaOf(m) === null),
  );
  const hasDraft = useAuiState(({ composer }) => active && composer.text.length > 0);
  const ask = useAskToReply();
  const [writing, setWriting] = useState(false);
  const abort = useRef<AbortController | null>(null);
  // The bar stays mounted across chat switches, so a draft still running belongs to the chat it started in.
  useEffect(() => () => abort.current?.abort(), [threadId]);
  if (thread?.soloAssistant) {
    const settings = thread.soloAssistant.assistant;
    const starters = showStarters ? (settings?.starters ?? []) : [];
    // A model loaded beside the chat's answers on its own, so only suggest one not loaded at all.
    const chosen = speakerModelOf(thread.soloAssistant)?.model;
    const wanted = chosen && !isExternalModelId(chosen.id) ? { modelId: chosen.id, ggufVariant: chosen.variant ?? null } : null;
    const suggested =
      showModelHint && wanted && !chatModelIsResident(wanted, checkpoint, variant ?? null) && !chatModelLoadedTarget(wanted, loadedModels)
        ? wanted.modelId
        : null;
    if (starters.length === 0 && !suggested) return null;
    return (
      <div className="flex min-w-0 items-start gap-1.5">
        <div className="min-w-0 flex-1">
          {starters.length ? (
            <AssistantStarters
              starters={starters}
              collapsed={started}
              faded={hasDraft}
              onPick={(text) => {
                aui.composer().setText(text);
                document.querySelector<HTMLTextAreaElement>(COMPOSER_INPUT_SELECTOR)?.focus();
              }}
            />
          ) : null}
        </div>
        {suggested ? (
          <button
            type="button"
            onClick={() => triggerShortcut("openModelPicker")}
            className={cn(CHIP, "mb-1.5 max-w-64 shrink-0 px-3 transition-opacity", hasDraft && "pointer-events-none opacity-0")}
            title={t("characters.assistants.suggestModelHint", { model: suggested })}
            data-testid="preferred-model"
          >
            <HugeiconsIcon icon={ArrowDataTransferHorizontalIcon} strokeWidth={1.8} className="size-3.5 shrink-0 text-muted-foreground" />
            <span className="truncate">{t("characters.assistants.suggestModel", { model: modelLabel(suggested) })}</span>
          </button>
        ) : null}
      </div>
    );
  }
  if (!thread || !threadId || !suggestions) return null;
  // Typing fades the row but keeps its space, so the composer never changes height; a running draft keeps it.
  const faded = hasDraft && !writing;
  const muted = new Set(thread.scene.cast.filter((m) => m.muted).map((m) => m.characterId));
  const canWrite = Boolean(checkpoint) && !isExternalModelId(checkpoint);

  async function write() {
    // The ref, not state: a second click before the re-render must stop the first draft, not start another.
    if (abort.current) {
      abort.current.abort();
      return;
    }
    const controller = new AbortController();
    abort.current = controller;
    setWriting(true);
    try {
      const origin = threadId!;
      const typed = aui.composer().getState().text;
      const text = await writeMyReply(origin, aui.thread().getState().messages, controller.signal);
      // Only into the same chat, and never over what the user typed while it was being written.
      const untouched = aui.composer().getState().text === typed;
      if (text && untouched && aui.threads().getState().mainThreadId === origin) aui.composer().setText(text);
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        toast.error(t("characters.chat.writeFailed"), { description: errorMessage(error) });
      }
    } finally {
      if (abort.current === controller) abort.current = null;
      setWriting(false);
    }
  }

  const solo = !thread.isGroup ? thread.cast[0] : null;
  return (
    <div
      className={cn(
        "character-speaker-bar flex min-w-0 items-center gap-1.5 px-0.5 pb-1.5 transition-opacity duration-150",
        faded && "pointer-events-none opacity-0",
      )}
      aria-label={t("characters.chat.nextReply")}
      aria-hidden={faded || undefined}
      inert={faded || undefined}
      data-faded={faded || undefined}
      data-testid="speaker-bar"
    >
      {solo ? (
        <button
          type="button"
          disabled={running}
          onClick={() => ask(solo.id, solo.name)}
          className={cn(CHIP, "min-w-0 pl-1 pr-3")}
          title={t("characters.chat.continueScene", { name: shortName(solo.name) })}
        >
          <Portrait subject={solo} className="size-6 shrink-0 rounded-full text-[0.65rem]" />
          <PlayIcon strokeWidth={2} className="size-3.5 shrink-0 text-muted-foreground" />
          <span className="truncate">{t("characters.chat.letContinue", { name: shortName(solo.name) })}</span>
        </button>
      ) : (
        <>
          <span className="mr-1 shrink-0 text-ui-12 font-medium text-muted-foreground max-sm:hidden">{t("characters.chat.nextReply")}</span>
          {/* Only the chips scroll, so Write my reply stays in reach however long the names are. */}
          <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto [mask-image:linear-gradient(to_right,#000_calc(100%-1.5rem),transparent)] [scrollbar-width:none]! [&::-webkit-scrollbar]:hidden!">
          {thread.cast.map((character) => {
            const speaking = runningSpeakerId === character.id;
            const isMuted = muted.has(character.id);
            return (
              <Tooltip key={character.id}>
                <TooltipTrigger asChild={true}>
                  <button
                    type="button"
                    disabled={running}
                    onClick={() => ask(character.id, character.name)}
                    aria-label={t("characters.chat.replyNow", { name: character.name })}
                    className={cn(
                      CHIP,
                      "pl-0.5 pr-3",
                      speaking && "bg-primary/15 ring-1 ring-primary/40 disabled:opacity-100",
                      isMuted && "opacity-55",
                    )}
                  >
                    <Portrait
                      subject={character}
                      className={cn("size-6 rounded-full text-[0.65rem]", speaking && "animate-pulse")}
                    />
                    <span className="max-w-40 truncate">{character.name}</span>
                  </button>
                </TooltipTrigger>
                <TooltipContent side="top" className="tooltip-compact">
                  {speaking ? t("characters.chat.speaking", { name: character.name }) : t("characters.chat.replyNow", { name: character.name })}
                </TooltipContent>
              </Tooltip>
            );
          })}
          </div>
        </>
      )}
      {canWrite ? (
        <button
          type="button"
          disabled={running && !writing}
          onClick={() => void write()}
          className={cn(CHIP, "ml-auto shrink-0 px-3 @max-md:size-8 @max-md:justify-center @max-md:px-0", writing && "bg-primary/12 text-foreground")}
          title={t("characters.chat.writeHint", { name: thread.persona.name })}
          aria-label={writing ? t("characters.chat.writing") : t("characters.chat.writeMyReply")}
          data-testid="write-my-reply"
        >
          <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.8} className={cn("size-3.5", writing && "animate-pulse")} />
          {/* A narrow composer keeps the icon, so the chips never wrap onto a second row. */}
          <span className="@max-md:hidden">
            {writing ? t("characters.chat.writing") : t("characters.chat.writeMyReply")}
          </span>
        </button>
      ) : null}
    </div>
  );
}

function AssistantStarters({
  starters,
  collapsed,
  faded,
  onPick,
}: {
  starters: string[];
  collapsed: boolean;
  faded: boolean;
  onPick: (text: string) => void;
}) {
  const t = useT();
  if (collapsed) {
    return (
      <div
        className={cn("flex min-w-0 items-center px-0.5 pb-1.5 transition-opacity duration-150", faded && "pointer-events-none opacity-0")}
        aria-hidden={faded || undefined}
        inert={faded || undefined}
        data-testid="assistant-starters-menu"
      >
        <DropdownMenu>
          <DropdownMenuTrigger asChild={true}>
            <button type="button" className={cn(CHIP, "px-3")}>
              <HugeiconsIcon icon={BubbleChatQuestionIcon} strokeWidth={1.8} className="size-3.5 text-muted-foreground" />
              {t("characters.assistants.starters")}
              <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.8} className="size-3.5 text-muted-foreground" />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" side="top" className="w-80 max-w-[calc(100vw-2rem)]">
            {starters.map((starter) => (
              <DropdownMenuItem key={starter} onSelect={() => onPick(starter)} className="whitespace-normal">
                {starter}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    );
  }
  return (
    <div
      className={cn(
        "flex min-w-0 items-center gap-1.5 overflow-x-auto px-0.5 pb-1.5 transition-opacity duration-150 [mask-image:linear-gradient(to_right,#000_calc(100%-1.5rem),transparent)] [scrollbar-width:none]! [&::-webkit-scrollbar]:hidden!",
        faded && "pointer-events-none opacity-0",
      )}
      aria-label={t("characters.assistants.starters")}
      aria-hidden={faded || undefined}
      inert={faded || undefined}
      data-testid="assistant-starters"
    >
      {starters.map((starter) => (
        <button key={starter} type="button" onClick={() => onPick(starter)} className={cn(CHIP, "max-w-72 px-3")} title={starter}>
          <span className="truncate">{starter}</span>
        </button>
      ))}
    </div>
  );
}

export function useCharacterComposerPlaceholder(): string | null {
  const t = useT();
  const thread = useCharacterChat();
  if (!thread) return null;
  return thread.isGroup
    ? t("characters.chat.placeholderGroup")
    : t("characters.chat.placeholder", { name: thread.cast[0].name });
}
