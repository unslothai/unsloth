// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { TrashIcon, Settings01Icon } from "@/lib/hugeicons-derived";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import {
  BubbleChatIcon,
  BubbleChatTemporaryIcon,
  Copy01Icon,
  Download01Icon,
  Edit03Icon,
  FileSyncIcon,
  StarIcon,
  StarOffIcon,
  TextIcon,
  UserSwitchIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useState, type ReactElement } from "react";
import {
  deleteCharacter,
  duplicateCharacter,
  exportCharacter,
  makePersonaFromCharacter,
  pickReplacementCard,
  toggleFavorite,
} from "../actions";
import type { Character } from "../types";

type CharacterActionsMenuProps = {
  character: Character;
  trigger: ReactElement;
  align?: "start" | "end";
  onChat?: () => void;
  onTemporaryChat?: () => void;
  onEdit?: () => void;
  onDuplicated?: (copy: Character) => void;
  onDeleted?: () => void;
};

export function CharacterActionsMenu({
  character,
  trigger,
  align = "end",
  onChat,
  onTemporaryChat,
  onEdit,
  onDuplicated,
  onDeleted,
}: CharacterActionsMenuProps) {
  const t = useT();
  const navigate = useNavigate();
  const [deleting, setDeleting] = useState(false);
  const [replacing, setReplacing] = useState(false);
  const copyName = () =>
    void copyToClipboard(character.name).then((copied) =>
      copied ? toast.success(t("characters.actions.nameCopied")) : toast.error(t("characters.actions.copyFailed")),
    );
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>{trigger}</DropdownMenuTrigger>
        <DropdownMenuContent align={align} className="min-w-52">
          {onChat ? (
            <DropdownMenuItem onSelect={onChat}>
              <HugeiconsIcon icon={BubbleChatIcon} strokeWidth={1.75} />
              {t("characters.actions.chat")}
            </DropdownMenuItem>
          ) : null}
          {onTemporaryChat ? (
            <DropdownMenuItem onSelect={onTemporaryChat}>
              <HugeiconsIcon icon={BubbleChatTemporaryIcon} strokeWidth={1.75} />
              {t("shell.commandPalette.newTemporaryChat")}
            </DropdownMenuItem>
          ) : null}
          {onEdit ? (
            <DropdownMenuItem onSelect={onEdit}>
              <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} />
              {t("characters.actions.edit")}
            </DropdownMenuItem>
          ) : null}
          {character.assistant ? (
            <DropdownMenuItem
              onSelect={() =>
                void navigate({ to: "/characters/$characterId/settings", params: { characterId: character.id } })
              }
            >
              <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} />
              {t("characters.assistants.settings")}
            </DropdownMenuItem>
          ) : null}
          {onChat || onTemporaryChat || onEdit || character.assistant ? <DropdownMenuSeparator /> : null}
          <DropdownMenuItem onSelect={() => void toggleFavorite(character)}>
            <HugeiconsIcon icon={character.favorite ? StarOffIcon : StarIcon} strokeWidth={1.75} />
            {character.favorite ? t("characters.unfavorite") : t("characters.favorite")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={copyName}>
            <HugeiconsIcon icon={TextIcon} strokeWidth={1.75} />
            {t("characters.actions.copyName")}
          </DropdownMenuItem>
          <DropdownMenuItem
            onSelect={() =>
              void duplicateCharacter(character, t).then((copy) => {
                if (copy) onDuplicated?.(copy);
              })
            }
          >
            <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} />
            {t("common.duplicate")}
          </DropdownMenuItem>
          <DropdownMenuSub>
            <DropdownMenuSubTrigger>
              <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} />
              {t("characters.actions.export")}
            </DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="min-w-44">
              <DropdownMenuItem onSelect={() => void exportCharacter(character, "png", t)}>
                {t("characters.actions.exportPng")}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => void exportCharacter(character, "json", t)}>
                {t("characters.actions.exportJson")}
              </DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
          {character.assistant ? null : (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => void makePersonaFromCharacter(character, t)}>
                <HugeiconsIcon icon={UserSwitchIcon} strokeWidth={1.75} />
                {t("characters.actions.useAsPersona")}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => setReplacing(true)}>
                <HugeiconsIcon icon={FileSyncIcon} strokeWidth={1.75} />
                {t("characters.actions.replace")}
              </DropdownMenuItem>
            </>
          )}
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive" onSelect={() => setDeleting(true)}>
            <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} />
            {t("common.delete")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <ConfirmDestructiveDialog
        open={replacing}
        title={t("characters.replaceTitle", { name: character.name })}
        description={t("characters.replaceBody", { name: character.name })}
        confirmLabel={t("characters.replaceConfirm")}
        onOpenChange={setReplacing}
        onConfirm={() => {
          setReplacing(false);
          // Still inside the confirm click, so the browser allows the file chooser.
          pickReplacementCard(character, t);
        }}
      />
      <ConfirmDestructiveDialog
        open={deleting}
        title={t("characters.deleteTitle", { name: character.name })}
        description={t("characters.deleteBody", { name: character.name })}
        confirmLabel={t("common.delete")}
        onOpenChange={setDeleting}
        onConfirm={() => {
          setDeleting(false);
          void deleteCharacter(character, t).then((ok) => {
            if (ok) onDeleted?.();
          });
        }}
      />
    </>
  );
}
