// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { useAppShellReadySignal } from "@/components/app-readiness";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { formatActivityTime } from "@/features/library/format";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import {
  BubbleChatIcon,
  Edit03Icon,
  MoreHorizontalIcon,
  StarIcon,
  UserGroupIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link, useNavigate } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { toggleFavorite, useOpenCharacterChat } from "../actions";
import { getCharacter, isNotFound, listCharacterChats } from "../api";
import { resolvePersona, useAccountName } from "../persona";
import { CharacterActionsMenu } from "../components/character-actions-menu";
import { LoadFailed } from "../components/load-failed";
import { Portrait } from "../components/portrait";
import { ActionText } from "../components/action-text";
import { viewAvatar } from "../images";
import { applyMacros } from "../prompt/macros";
import { useCharactersStore } from "../store";
import type { CharacterChatSummary } from "../types";

export function CharacterProfilePage({ characterId }: { characterId: string }) {
  const t = useT();
  const locale = useLocale();
  const navigate = useNavigate();
  const character = useCharactersStore((s) => s.characters[characterId]);
  const characters = useCharactersStore((s) => s.characters);
  const chatIndex = useCharactersStore((s) => s.chatIndex);
  const personas = useCharactersStore((s) => s.personas);
  const [missing, setMissing] = useState(false);
  // A failed read that is not a 404 shows a retry instead of an endless skeleton.
  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [chats, setChats] = useState<CharacterChatSummary[] | null>(null);
  const [moreChats, setMoreChats] = useState(false);
  const { open: openChat, starting } = useOpenCharacterChat();
  const accountName = useAccountName();
  const [notesOpen, setNotesOpen] = useState(false);
  useAppShellReadySignal();

  useEffect(() => {
    let live = true;
    getCharacter(characterId)
      .then((loaded) => live && useCharactersStore.getState().upsert(loaded))
      .catch((error) => live && (isNotFound(error) ? setMissing(true) : setLoadFailed(true)));
    listCharacterChats(characterId)
      .then((list) => {
        if (!live) return;
        setChats(list.chats);
        setMoreChats(list.hasMore);
      })
      .catch(() => live && setChats([]));
    const store = useCharactersStore.getState();
    void store.refreshIndex().catch(() => undefined);
    if (store.status === "idle") void store.refresh().catch(() => undefined);
    if (store.personasStatus === "idle") void store.refreshPersonas().catch(() => undefined);
    return () => {
      live = false;
    };
  }, [characterId, attempt]);

  // Addressed to the persona a new chat would use, as the chat itself will be.
  const greeting = useMemo(() => {
    if (!character) return "";
    const user = resolvePersona(null, personas, accountName).name || "User";
    return applyMacros(character.firstMes, { char: character.name, user }).trim();
  }, [character, personas, accountName]);

  if (missing && !character) {
    return (
      <main className="mx-auto overflow-x-clip flex w-full max-w-5xl flex-col items-start gap-4 px-6 pt-10 phone:pt-1.5 font-heading max-sm:px-4 sm:px-10">
        <BackLink />
        <p className="text-ui-16 text-muted-foreground">{t("characters.notFound")}</p>
      </main>
    );
  }
  if (loadFailed && !character) {
    return (
      <main className="mx-auto overflow-x-clip flex w-full max-w-5xl flex-col items-start gap-4 px-6 pt-10 phone:pt-1.5 font-heading max-sm:px-4 sm:px-10">
        <BackLink />
        <LoadFailed
          className="self-stretch"
          onRetry={() => {
            setLoadFailed(false);
            setAttempt((n) => n + 1);
          }}
        />
      </main>
    );
  }
  if (!character) {
    return (
      <main className="mx-auto overflow-x-clip w-full max-w-5xl px-6 pt-10 phone:pt-14 font-heading max-sm:px-4 sm:px-10">
        <div className="grid gap-10 md:grid-cols-[minmax(0,320px)_1fr]">
          <Skeleton className="aspect-[2/3] w-full rounded-[28px]" />
          <div className="flex flex-col gap-4">
            <Skeleton className="h-10 w-64 rounded-xl" />
            <Skeleton className="h-4 w-48 rounded-lg" />
            <Skeleton className="h-28 w-full rounded-2xl" />
          </div>
        </div>
      </main>
    );
  }

  const greetingsCount = [character.firstMes, ...character.alternateGreetings].filter((g) => g.trim()).length;
  const loreCount = character.characterBook?.entries.length ?? 0;
  const latest = chats?.find((entry) => !entry.archived) ?? null;
  const meta = [
    character.creator ? t("characters.profile.by", { creator: character.creator }) : null,
    character.characterVersion ? t("characters.profile.version", { version: character.characterVersion }) : null,
  ].filter(Boolean);

  return (
    <main className="mx-auto w-full max-w-5xl 4xl:max-w-6xl page-top px-6 pb-16 font-heading max-sm:px-4 sm:px-10">
      <BackLink assistant={Boolean(character.assistant)} phoneTitle={character.name} />
      <div className="mt-5 grid gap-8 md:grid-cols-[minmax(0,300px)_1fr] lg:gap-12">
        <div className="md:sticky md:top-8 md:self-start">
          <Portrait
            subject={character}
            variant="card"
            label={t("characters.actions.viewPicture")}
            className={cn(
              character.assistant ? "aspect-square" : "aspect-[2/3]",
              "w-full max-w-75 rounded-[28px] shadow-[0_24px_48px_-28px_rgb(0_0_0/0.55)] max-md:mx-auto max-md:max-w-60",
            )}
            onClick={character.hasAvatar ? () => viewAvatar("character", character.id, character.name, character.avatarRev) : undefined}
          />
        </div>

        <div className="flex min-w-0 flex-col gap-7">
          <header className="flex flex-col gap-3">
            <div className="flex items-start gap-3">
              <h1 className="min-w-0 flex-1 text-ui-34 font-semibold leading-[1.05] tracking-[-0.028em] text-foreground">
                {character.name}
              </h1>
              <Button
                variant="ghost"
                size="icon"
                className="mt-1 rounded-full"
                aria-pressed={character.favorite}
                aria-label={character.favorite ? t("characters.unfavorite") : t("characters.favorite")}
                onClick={() => void toggleFavorite(character)}
              >
                <HugeiconsIcon
                  icon={StarIcon}
                  strokeWidth={1.75}
                  className={cn("size-5", character.favorite && "fill-amber-400 text-amber-400")}
                />
              </Button>
            </div>
            {meta.length || character.tags.length ? (
              <div className="flex flex-wrap items-center gap-2 text-ui-14 text-muted-foreground">
                {meta.length ? <span>{meta.join(" · ")}</span> : null}
                {character.tags.map((tag) => (
                  <span key={tag} className="inline-flex h-6 items-center rounded-full bg-muted px-2.5 text-ui-12 font-medium dark:bg-card">
                    <span className="relative top-[0.07em]">{tag}</span>
                  </span>
                ))}
              </div>
            ) : null}
            <div className="mt-1 flex flex-wrap items-center gap-2">
              <Button variant="primary" className="h-control rounded-full py-0" disabled={starting} onClick={() => void openChat([character.id])}>
                <HugeiconsIcon icon={BubbleChatIcon} strokeWidth={1.75} className="size-icon" />
                <span className="relative top-[0.07em]">{t("characters.actions.chat")}</span>
              </Button>
              {latest ? (
                <Button
                  variant="outline"
                  className="h-control rounded-full py-0"
                  onClick={() => void navigate({ to: "/chat", search: { thread: latest.threadId } })}
                >
                  <span className="relative top-[0.07em]">{t("characters.actions.continue")}</span>
                </Button>
              ) : null}
              <Button
                variant="outline"
                className="h-control rounded-full py-0"
                onClick={() => void navigate({ to: "/characters/$characterId/edit", params: { characterId: character.id } })}
              >
                <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} className="size-icon" />
                <span className="relative top-[0.07em]">{t("characters.actions.edit")}</span>
              </Button>
              {character.assistant ? (
                <Button
                  variant="outline"
                  className="h-control rounded-full py-0"
                  onClick={() => void navigate({ to: "/characters/$characterId/settings", params: { characterId: character.id } })}
                >
                  <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-icon" />
                  <span className="relative top-[0.07em]">{t("characters.assistants.settings")}</span>
                </Button>
              ) : null}
              <CharacterActionsMenu
                character={character}
                align="start"
                onTemporaryChat={() => void openChat([character.id], { temporary: true })}
                onDuplicated={(copy) => void navigate({ to: "/characters/$characterId", params: { characterId: copy.id } })}
                onDeleted={() => void navigate({ to: character.assistant ? "/assistants" : "/characters" })}
                trigger={
                  <Button variant="ghost" size="icon" className="rounded-full" aria-label={t("characters.moreActions", { name: character.name })}>
                    <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-icon" />
                  </Button>
                }
              />
            </div>
          </header>

          {greeting ? (
            <section className="relative rounded-[22px] bg-muted/70 px-5 py-4 dark:bg-card">
              <p className="line-clamp-6 whitespace-pre-wrap font-sans text-ui-15 leading-relaxed text-foreground/90 [font-weight:410]">
                <ActionText text={greeting} />
              </p>
              <p className="mt-2 text-ui-12 text-muted-foreground">
                {character.assistant ? (
                  character.assistant.starters.length === 1
                    ? t("characters.assistants.startersOne")
                    : t("characters.assistants.startersMany", { count: character.assistant.starters.length })
                ) : (
                  <>
                {greetingsCount === 1
                  ? t("characters.profile.greetingsOne")
                  : t("characters.profile.greetingsMany", { count: greetingsCount })}
                {loreCount
                  ? ` · ${loreCount === 1 ? t("characters.profile.lorebookEntriesOne") : t("characters.profile.lorebookEntriesMany", { count: loreCount })}`
                  : ""}
                  </>
                )}
              </p>
            </section>
          ) : null}

          <section className="flex flex-col gap-2">
            <h2 className="text-ui-13 font-semibold uppercase tracking-[0.06em] text-muted-foreground">
              {character.assistant ? t("characters.assistants.about") : t("characters.profile.creatorNotes")}
            </h2>
            {character.creatorNotes.trim() ? (
              <>
                <p
                  className={cn(
                    "whitespace-pre-wrap font-sans text-ui-15 leading-relaxed text-foreground/85",
                    !notesOpen && "line-clamp-5",
                  )}
                >
                  {character.creatorNotes.trim()}
                </p>
                {character.creatorNotes.length > 320 ? (
                  <button
                    type="button"
                    className="self-start text-ui-13 font-medium text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
                    onClick={() => setNotesOpen((open) => !open)}
                  >
                    {notesOpen ? t("characters.profile.showLess") : t("characters.profile.showMore")}
                  </button>
                ) : null}
              </>
            ) : (
              <p className="text-ui-14 text-muted-foreground">{t("characters.profile.noNotes")}</p>
            )}
          </section>

          <section className="flex flex-col gap-2">
            <h2 className="text-ui-13 font-semibold uppercase tracking-[0.06em] text-muted-foreground">
              {t("characters.profile.chats")}
            </h2>
            {chats === null ? (
              <Skeleton className="h-14 w-full rounded-2xl" />
            ) : chats.length === 0 ? (
              <p className="text-ui-14 text-muted-foreground">{t("characters.profile.noChats", { name: character.name })}</p>
            ) : (
              <ul className="flex flex-col" data-testid="character-chats">
                {chats.map((entry) => {
                  const others = (chatIndex[entry.threadId] ?? [])
                    .filter((id) => id !== character.id)
                    .map((id) => characters[id]?.name)
                    .filter(Boolean);
                  return (
                    <li key={entry.threadId}>
                      <Link
                        to="/chat"
                        search={{ thread: entry.threadId }}
                        className="flex items-center gap-3 rounded-xl px-3 py-2.5 transition-colors hover:bg-muted/70 dark:hover:bg-card"
                      >
                        <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-muted text-muted-foreground dark:bg-card">
                          <HugeiconsIcon
                            icon={entry.castSize > 1 ? UserGroupIcon : BubbleChatIcon}
                            strokeWidth={1.75}
                            className="size-4"
                          />
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-ui-15 text-foreground">{entry.title}</span>
                          {others.length ? (
                            <span className="block truncate text-ui-12 text-muted-foreground">
                              {t("characters.profile.groupWith", { names: others.join(", ") })}
                            </span>
                          ) : null}
                        </span>
                        <span className="shrink-0 text-ui-12 text-muted-foreground">
                          {formatActivityTime(entry.updatedAt, locale, t)}
                        </span>
                      </Link>
                    </li>
                  );
                })}
              </ul>
            )}
            {chats && moreChats ? (
              <p className="px-3 text-ui-12 text-muted-foreground">
                {t("characters.profile.olderChatsHidden", { count: chats.length })}
              </p>
            ) : null}
          </section>
        </div>
      </div>

    </main>
  );
}

function BackLink({ assistant = false, phoneTitle }: { assistant?: boolean; phoneTitle?: string }) {
  const t = useT();
  return (
    <Link
      to={assistant ? "/assistants" : "/characters"}
      data-phone-title={phoneTitle}
      className="inline-flex items-center gap-1.5 rounded-full phone:ml-9 phone:h-9 text-ui-14 font-medium text-muted-foreground transition-colors hover:text-foreground"
    >
      <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={1.75} className="size-4" />
      {assistant ? t("characters.assistants.allAssistants") : t("characters.allCharacters")}
    </Link>
  );
}
