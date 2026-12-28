// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { useSeen } from "@/hooks/use-seen";
import { useT } from "@/i18n";
import { CARD_SHADOW } from "@/features/library/surface";
import { cn } from "@/lib/utils";
import { MoreHorizontalIcon, StarIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";
import { useCharacterPreferences } from "../preferences-store";
import type { Character } from "../types";
import { CharacterActionsMenu } from "./character-actions-menu";
import { Portrait } from "./portrait";

type CharacterCardProps = {
  character: Character;
  selecting: boolean;
  selected: boolean;
  onOpen: () => void;
  onChat: () => void;
  onTemporaryChat: () => void;
  onToggleSelect: () => void;
  onFavorite: () => void;
  onEdit: () => void;
};

export function CharacterCard({
  character,
  selecting,
  selected,
  onOpen,
  onChat,
  onTemporaryChat,
  onToggleSelect,
  onFavorite,
  onEdit,
}: CharacterCardProps) {
  const t = useT();
  const holder = useRef<HTMLDivElement>(null);
  // A large library would otherwise fetch every picture at once.
  const seen = useSeen(holder);
  const square = useCharacterPreferences((s) => s.cardShape === "square") || Boolean(character.assistant);
  const flat = Boolean(character.assistant) && !character.hasAvatar;
  const chats =
    character.chatCount === 0
      ? null
      : character.chatCount === 1
        ? t("characters.chatsOne")
        : t("characters.chatsMany", { count: character.chatCount });
  return (
    <div
      ref={holder}
      className={cn(
        "group/char relative isolate overflow-hidden rounded-[22px] bg-muted ring-1 ring-black/[0.04] dark:ring-white/[0.06]",
        flat ? CARD_SHADOW : "shadow-[0_1px_0_rgb(0_0_0/0.04)]",
        // The portrait covers the button, so its keyboard focus shows on the card.
        "has-[[data-card-open]:focus-visible]:ring-2 has-[[data-card-open]:focus-visible]:ring-ring",
        // Chat and the checkbox take the description's place while they show.
        "hover:[--card-note-opacity:0] has-[[data-card-action]:focus-visible]:[--card-note-opacity:0]",
        selected && "ring-2 ring-primary dark:ring-primary",
      )}
      data-character-card={character.id}
    >
      <button
        type="button"
        data-card-open={true}
        className="block w-full cursor-pointer text-left focus-visible:outline-none"
        onClick={selecting ? onToggleSelect : onOpen}
        aria-pressed={selecting ? selected : undefined}
        aria-label={character.name}
      >
        <Portrait
          subject={seen ? character : { ...character, hasAvatar: false }}
          variant="card"
          liftEmoji={true}
          className={cn(
            "w-full transition-[filter,background-color] duration-150",
            flat
              ? "group-hover/char:bg-neutral-100 dark:group-hover/char:bg-accent/60"
              : "group-hover/char:brightness-[1.08]",
            square ? "aspect-square max-[24rem]:aspect-[4/5]" : "aspect-[2/3]",
          )}
        />
        {flat ? null : (
          <span className="pointer-events-none absolute inset-x-0 bottom-0 h-2/5 bg-gradient-to-t from-black/75 via-black/30 to-transparent" />
        )}
      </button>

      <div
        className={cn(
          "pointer-events-none absolute inset-x-0 bottom-0 flex flex-col gap-0.5 px-4 pb-4",
          flat ? "text-foreground" : "text-white",
        )}
      >
        {chats ? <span className={cn("text-ui-12", flat ? "text-muted-foreground" : "text-white/75")}>{chats}</span> : null}
        <span
          className={cn(
            "line-clamp-2 font-heading text-ui-16 font-semibold leading-tight",
            !flat && "[text-shadow:0_1px_2px_rgb(0_0_0/0.35)]",
          )}
        >
          {character.name}
        </span>
        {character.assistant && character.creatorNotes.trim() ? (
          <span
            className={cn(
              "line-clamp-2 min-h-[2lh] text-ui-12 leading-snug transition-opacity",
              flat ? "text-muted-foreground" : "text-white/80",
              selecting ? "pr-7" : "opacity-[var(--card-note-opacity,1)]",
            )}
          >
            {character.creatorNotes}
          </span>
        ) : null}
      </div>
      <Checkbox
        checked={selected}
        onCheckedChange={onToggleSelect}
        data-card-action={true}
        aria-label={t("characters.selectCharacter", { name: character.name })}
        className={cn(
          "absolute bottom-4 right-3 size-6 rounded-full border-2 border-white/90 bg-black/45 text-white shadow-md backdrop-blur-[2px] transition-opacity data-checked:border-white data-checked:bg-white data-checked:text-neutral-900 dark:bg-black/45 dark:data-checked:bg-white [&_svg]:size-4",
          selecting || selected
            ? "opacity-100"
            : "opacity-0 focus-visible:opacity-100 group-hover/char:opacity-100 pointer-coarse:hidden",
        )}
      />
      {selecting ? null : (
        <>
          <button
            type="button"
            onClick={onFavorite}
            aria-label={character.favorite ? t("characters.unfavorite") : t("characters.favorite")}
            aria-pressed={character.favorite}
            className={cn(
              "absolute left-2 top-2 flex size-8 cursor-pointer items-center justify-center rounded-full text-white transition-opacity focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/80",
              character.favorite
                ? "opacity-100"
                : "bg-black/35 opacity-0 backdrop-blur-[2px] group-hover/char:opacity-100 pointer-coarse:opacity-100",
            )}
          >
            <HugeiconsIcon
              icon={StarIcon}
              strokeWidth={1.8}
              className={cn("size-4", character.favorite && "fill-amber-300 text-amber-300 drop-shadow")}
            />
          </button>
          <div className="absolute right-2 top-2 flex items-center gap-1 opacity-0 transition-opacity focus-within:opacity-100 group-hover/char:opacity-100 has-[[aria-expanded=true]]:opacity-100 pointer-coarse:opacity-100">
            <CharacterActionsMenu
              character={character}
              onChat={onChat}
              onTemporaryChat={onTemporaryChat}
              onEdit={onEdit}
              trigger={
                <button
                  type="button"
                  aria-label={t("characters.moreActions", { name: character.name })}
                  className="flex size-8 cursor-pointer items-center justify-center rounded-full bg-black/30 text-white backdrop-blur-[2px] hover:bg-black/45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/80"
                >
                  <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.8} className="size-4" />
                </button>
              }
            />
          </div>
          <Button
            type="button"
            size="sm"
            variant="primary"
            onClick={onChat}
            data-card-action={true}
            // Hidden on touch; the hover color is opaque so the name does not show through.
            className="absolute bottom-3 left-3 rounded-full opacity-0 shadow-md transition-opacity hover:bg-[color-mix(in_oklab,var(--primary),black_12%)] focus-visible:opacity-100 group-hover/char:opacity-100 pointer-coarse:hidden dark:hover:bg-[color-mix(in_oklab,var(--primary),white_12%)]"
          >
            {t("characters.chatAction")}
          </Button>
        </>
      )}
    </div>
  );
}
