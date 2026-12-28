// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PictureEdit } from "@/components/image-viewer";
import { MAX_CHAT_IMAGE_BYTES, normalizeChatImage } from "./image-normalize.ts";
import { draftFileNow, replaceDraftFile } from "./utils/draft-files.ts";

type PhotoEdit = { id: string; toolOnly: boolean; waits: () => boolean; file: Promise<File> };
const photoEdits = new WeakMap<File, PhotoEdit>();
export const photoEditOf = (file: File): PhotoEdit | undefined => photoEdits.get(file);
const editedPhotos = new WeakSet<File>();
export const isEditedPhoto = (file: File): boolean => editedPhotos.has(file);

type PhotoComposer = {
  getState: () => { attachments: readonly { id: string; name: string; file?: File; mcpToolOnly?: boolean }[] };
  addAttachment: (file: File) => Promise<void>;
};

/** Puts the edit where attachment `id` is, for as long as that waits in the composer. */
export async function replacePhoto(
  composer: () => PhotoComposer,
  id: string,
  load: () => Promise<Blob>,
  { picture, cutout, original }: PictureEdit,
): Promise<boolean> {
  const waiting = () => composer().getState().attachments.find((attachment) => attachment.id === id);
  let attachment = waiting();
  const blob = attachment?.file ?? (await load());
  // A model can outlast a switch of chats: the photo waits in the draft of its chat, or is back under a new id.
  const kept = !attachment && blob instanceof File ? draftFileNow(blob) : undefined;
  if (kept) attachment = composer().getState().attachments.find(({ file }) => file === kept);
  if (!attachment && !kept) return false;
  id = attachment?.id ?? id;
  const mcpToolOnly = attachment?.mcpToolOnly;
  const photo = kept ?? (blob instanceof File ? blob : new File([blob], attachment?.name ?? "", { type: blob.type }));
  const { name } = photo;
  // As PNG a photo is several times its size.
  const asJpeg = photo.type === "image/jpeg" && !cutout;
  const limit = mcpToolOnly ? 10 * 1024 * 1024 : MAX_CHAT_IMAGE_BYTES;
  const file = picture(asJpeg ? "image/jpeg" : "image/png").then(async (made) => {
    if (!made || made instanceof File) return made ?? photo;
    const { type } = made;
    let edited = new File([made], name.replace(/\.[^.]*$/, "") + (type === "image/jpeg" ? ".jpg" : type.replace("image/", ".")), { type });
    if (type !== "image/jpeg" && (asJpeg || made.size > limit)) edited = await normalizeChatImage(edited, "image/jpeg");
    if (!original) editedPhotos.add(edited);
    return edited;
  });
  if (!attachment) {
    await replaceDraftFile(photo, await file);
    return true;
  }
  photoEdits.set(photo, { id, toolOnly: Boolean(mcpToolOnly), waits: () => waiting() !== undefined, file });
  try {
    await composer().addAttachment(photo);
    await file;
  } finally {
    photoEdits.delete(photo);
  }
  return waiting() !== undefined;
}
