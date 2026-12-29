// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PictureEdit } from "@/components/image-viewer";
import { MAX_CHAT_IMAGE_BYTES, normalizeChatImage } from "./image-normalize.ts";
import { draftFileNow, replaceDraftFile } from "./utils/draft-files.ts";

export type PhotoEdit = {
  id: string;
  /** What the photo was attached for. Unknown while its chat is closed. */
  toolOnly?: boolean;
  file: Promise<File>;
  /** What the message keeps if this edit fails. */
  otherwise: Promise<File>;
  /** Set once a composer takes the edit: `file`, checked and read for the message. */
  ready?: Promise<{ file: File }>;
};
const photoEdits = new WeakMap<File, PhotoEdit>();
export const photoEditOf = (file: File): PhotoEdit | undefined => photoEdits.get(file);
const resultOf = async ({ ready, file }: PhotoEdit): Promise<File> => (ready ? (await ready).file : file);
const editedPhotos = new WeakSet<File>();
export const isEditedPhoto = (file: File): boolean => editedPhotos.has(file);
const sentPhotos = new WeakSet<File>();
/** In a changed question a photo goes out for what it was sent for, edited or not. */
export const isSentPhoto = (file: File): boolean => sentPhotos.has(file);

type WaitingPhoto = { id: string; file?: File; mcpToolOnly?: boolean };
type PhotoComposer = {
  getState: () => { attachments: readonly (WaitingPhoto & { name: string })[] };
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
  if (attachment && !attachment.file) sentPhotos.add(photo);
  const { name } = photo;
  // As PNG a photo is several times its size.
  const asJpeg = photo.type === "image/jpeg" && !cutout;
  const limit = mcpToolOnly ? 10 * 1024 * 1024 : MAX_CHAT_IMAGE_BYTES;
  const earlier = photoEdits.get(photo);
  const file = picture(asJpeg ? "image/jpeg" : "image/png").then(async (made) => {
    if (!made) return earlier ? resultOf(earlier) : photo;
    if (made instanceof File) return made;
    const { type } = made;
    let edited = new File([made], name.replace(/\.[^.]*$/, "") + (type === "image/jpeg" ? ".jpg" : type.replace("image/", ".")), { type });
    if (made.size > limit || (asJpeg && type !== "image/jpeg")) edited = await normalizeChatImage(edited, "image/jpeg");
    if (!original) editedPhotos.add(edited);
    if (sentPhotos.has(photo)) sentPhotos.add(edited);
    return edited;
  });
  const edit: PhotoEdit = {
    id,
    toolOnly: attachment && Boolean(mcpToolOnly),
    file,
    otherwise: earlier ? resultOf(earlier).catch(() => earlier.otherwise) : Promise.resolve(photo),
  };
  // Also for a chat that is opened again before the edit ends: its photo then waits for it.
  photoEdits.set(photo, edit);
  const newest = () => photoEdits.get(photo) === edit;
  const place = async () => {
    if (attachment) await composer().addAttachment(photo);
    // A chat that is opened again meanwhile can take the edit.
    await file;
    const edited = await resultOf(edit);
    if (waiting()) return true;
    // Its chat was left meanwhile.
    const there = draftFileNow(photo);
    if (there === photo && newest()) await replaceDraftFile(photo, edited);
    return there !== undefined;
  };
  const placed = place().finally(() => newest() && photoEdits.delete(photo));
  placed.catch(() => undefined);
  await resultOf(edit);
  return placed;
}

/** For a chat that is open again: an edit made while it was closed goes in, or holds the message until it is done. */
export async function catchUpPhoto(composer: () => PhotoComposer, { id, file, mcpToolOnly }: WaitingPhoto): Promise<void> {
  const now = file && draftFileNow(file);
  if (!now) return;
  const edit = photoEdits.get(now);
  if (edit && !edit.ready) {
    Object.assign(edit, { id, toolOnly: Boolean(mcpToolOnly) });
    await composer().addAttachment(now);
  } else if (now !== file) await replacePhoto(composer, id, async () => file, { picture: async () => now });
}
