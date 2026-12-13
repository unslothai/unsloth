// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useNativeFileDrop } from "@/features/native-intents";
import { useT } from "@/i18n";
import { openFilePicker } from "@/lib/open-file-picker";
import { cn } from "@/lib/utils";
import { ImageIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { AVATAR_ACCEPT, AVATAR_EXTENSIONS, avatarFits, type AvatarChoice } from "../../avatar-upload";
import type { Character } from "../../types";
import { Portrait } from "../portrait";

export function PortraitPicker({
  original,
  name,
  avatar,
  previewUrl,
  onChange,
  emoji,
}: {
  original: Character | null;
  name: string;
  /** An assistant's emoji, shown while there is no picture; set (even empty) for an assistant, whose frame is square. */
  emoji?: string;
  avatar: AvatarChoice;
  previewUrl: string | null;
  onChange: (avatar: AvatarChoice) => void;
}) {
  const t = useT();
  const choose = (file: File | undefined) => {
    if (file && avatarFits(file, t)) onChange(file);
  };
  // useNativeFileDrop also catches drops in Unsloth Desktop.
  const drop = useNativeFileDrop({
    onFiles: (files) => choose(files[0]),
    accept: AVATAR_EXTENSIONS,
    multiple: false,
  });
  const hasAvatar = avatar === "remove" ? false : Boolean(previewUrl) || Boolean(original?.hasAvatar);
  return (
    <>
      <div
        className={cn(
          "group/avatar relative overflow-hidden rounded-[24px] ring-1 ring-black/[0.05] max-md:mx-auto max-md:w-52 dark:ring-white/[0.06]",
          drop.dragging && "ring-2 ring-primary",
        )}
        ref={drop.ref}
        {...drop.dragHandlers}
      >
        <Portrait
          subject={{ id: original?.id, name: name || "?", hasAvatar, avatarRev: original?.avatarRev ?? 0, assistant: { emoji } }}
          imageUrl={previewUrl ?? (avatar === "remove" ? null : undefined)}
          variant="card"
          className={emoji === undefined ? "aspect-[2/3] w-full" : "aspect-square w-full"}
        />
        <button
          type="button"
          onClick={() => openFilePicker(AVATAR_ACCEPT, ([file]) => choose(file))}
          className={cn(
            "absolute inset-0 flex cursor-pointer flex-col items-center justify-end gap-1 bg-gradient-to-t from-black/60 via-black/0 to-transparent pb-4 text-white opacity-0 transition-opacity focus-visible:opacity-100 focus-visible:outline-none group-hover/avatar:opacity-100 pointer-coarse:opacity-100",
            drop.dragging && "opacity-100",
          )}
        >
          <HugeiconsIcon icon={ImageIcon} strokeWidth={1.6} className="size-6" />
          <span className="text-ui-13 font-medium">
            {drop.dragging
              ? t("characters.editor.dropPicture")
              : hasAvatar
                ? t("characters.editor.changePicture")
                : t("characters.editor.uploadPicture")}
          </span>
        </button>
      </div>
      {hasAvatar ? (
        <Button variant="ghost" size="sm" className="-mt-2 self-center" onClick={() => onChange("remove")}>
          {t("characters.editor.removePicture")}
        </Button>
      ) : null}
    </>
  );
}
