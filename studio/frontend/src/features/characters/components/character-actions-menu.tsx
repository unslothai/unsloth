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
import { useLocale } from "@/i18n/locale-store";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import {
  AiTranslateIcon,
  BubbleChatIcon,
  Copy01Icon,
  Download01Icon,
  Edit03Icon,
  FileSyncIcon,
  StarIcon,
  StarOffIcon,
  TextIcon,
  Undo02Icon,
  UserSwitchIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState, type ReactElement } from "react";
import {
  deleteCharacter,
  duplicateCharacter,
  exportCharacter,
  makePersonaFromCharacter,
  pickReplacementCard,
  toggleFavorite,
} from "../actions";
// eslint-disable-next-line no-restricted-imports -- leaf import; the page barrel is the lazy route.
import { findTranslateLanguage, translateLanguageLabel } from "@/features/translate/languages";
import { hasOriginal, targetLanguageFor } from "../translate-settings";
import { restoreCharacterSettings, translateCharacterSettings } from "../translate-run";
import type { Character } from "../types";

type CharacterActionsMenuProps = {
  character: Character;
  trigger: ReactElement;
  align?: "start" | "end";
  onChat?: () => void;
  onEdit?: () => void;
  onDuplicated?: (copy: Character) => void;
  onDeleted?: () => void;
};

export function CharacterActionsMenu({
  character,
  trigger,
  align = "end",
  onChat,
  onEdit,
  onDuplicated,
  onDeleted,
}: CharacterActionsMenuProps) {
  const t = useT();
  const locale = useLocale();
  const [deleting, setDeleting] = useState(false);
  const [replacing, setReplacing] = useState(false);
  const [translating, setTranslating] = useState(false);
  const copyName = () =>
    void copyToClipboard(character.name).then((copied) =>
      copied ? toast.success(t("characters.actions.nameCopied")) : toast.error(t("characters.actions.copyFailed")),
    );
  const translate = () => {
    const code = targetLanguageFor(locale);
    const language = code ? findTranslateLanguage(code) : undefined;
    if (!language) {
      // Answering in English would look like a translation and be wrong, so say so instead.
      toast.error(t("characters.translate.unsupportedLanguage", { language: locale }));
      return;
    }
    setTranslating(true);
    void translateCharacterSettings(character, locale)
      .then((result) => {
        if ("character" in result) {
          toast.success(
            t("characters.translate.done", {
              name: result.character.name,
              language: translateLanguageLabel(language, locale),
            }),
          );
          return;
        }
        toast.error(
          result.failure === "noModel"
            ? t("characters.translate.noModel")
            : t("characters.translate.failed"),
        );
      })
      .finally(() => setTranslating(false));
  };
  const restore = () => {
    setTranslating(true);
    void restoreCharacterSettings(character)
      .then((result) => {
        if ("character" in result) {
          toast.success(t("characters.translate.restored", { name: result.character.name }));
          return;
        }
        toast.error(t("characters.translate.restoreFailed"));
      })
      .finally(() => setTranslating(false));
  };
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
          {onEdit ? (
            <DropdownMenuItem onSelect={onEdit}>
              <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} />
              {t("characters.actions.edit")}
            </DropdownMenuItem>
          ) : null}
          {onChat || onEdit ? <DropdownMenuSeparator /> : null}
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
              <DropdownMenuSeparator />
              <DropdownMenuItem disabled={translating} onSelect={translate}>
                <HugeiconsIcon icon={AiTranslateIcon} strokeWidth={1.75} />
                {t("characters.actions.translateSettings")}
              </DropdownMenuItem>
              {hasOriginal(character) ? (
                <DropdownMenuItem disabled={translating} onSelect={restore}>
                  <HugeiconsIcon icon={Undo02Icon} strokeWidth={1.75} />
                  {t("characters.actions.restoreOriginal")}
                </DropdownMenuItem>
              ) : null}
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
