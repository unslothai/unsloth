// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PictureEdit } from "@/components/image-viewer";
import { MAX_CHAT_IMAGE_BYTES, normalizeChatImage } from "./image-normalize.ts";
import { draftFileNow, replaceDraftFile } from "./utils/draft-files.ts";

export type PhotoEdit = {
  id: string;
  toolOnly?: boolean;
  file: Promise<File>;
  otherwise: Promise<File>;
  ready?: Promise<{ file: File }>;
};
const photoEdits = new WeakMap<File, PhotoEdit>();
export const photoEditOf = (file: File): PhotoEdit | undefined => photoEdits.get(file);
const resultOf = async ({ ready, file }: PhotoEdit): Promise<File> => (ready ? (await ready).file : file);
const editedPhotos = new WeakSet<File>();
export const isEditedPhoto = (file: File): boolean => editedPhotos.has(file);
const sentPhotos = new WeakSet<File>();
export const isSentPhoto = (file: File): boolean => sentPhotos.has(file);

type WaitingPhoto = { id: string; file?: File; mcpToolOnly?: boolean };
type PhotoComposer = {
  getState: () => { attachments: readonly (WaitingPhoto & { name: string })[] };
  addAttachment: (file: File) => Promise<void>;
};

export function composerPhoto(
  composer: () => PhotoComposer,
  id: string,
  name: string,
  read: () => Promise<Blob>,
  toolOnly: boolean,
) {
  // The editor opens only after load. A second fetch here would leave Send enabled.
  let source: Promise<File> | undefined;
  const load = () => (source ??= read()
    .then((blob) => blob instanceof File ? blob : new File([blob], name, { type: blob.type }))
    .catch((error) => {
      source = undefined;
      throw error;
    }));
  return { load, replace: (edit: PictureEdit) => replacePhoto(composer, id, load, edit, toolOnly) };
}

export async function replacePhoto(
  composer: () => PhotoComposer,
  id: string,
  load: () => Promise<File>,
  { picture, cutout, original }: PictureEdit,
  originalToolOnly?: boolean,
): Promise<boolean> {
  const waiting = () => composer().getState().attachments.find((attachment) => attachment.id === id);
  let attachment = waiting();
  let photo = attachment?.file ?? (await load());
  if (!attachment) {
    const kept = draftFileNow(photo);
    if (!kept) return false;
    photo = kept;
    attachment = composer().getState().attachments.find(({ file }) => file === photo);
  } else if (!attachment.file) {
    attachment = waiting();
    if (!attachment) return false;
    photo = attachment.file ?? photo;
    sentPhotos.add(photo);
  }
  id = attachment?.id ?? id;
  const mcpToolOnly = attachment ? Boolean(attachment.mcpToolOnly) : originalToolOnly;
  const { name } = photo;
  const asJpeg = photo.type === "image/jpeg" && !cutout;
  const limit = mcpToolOnly ? 10 * 1024 * 1024 : MAX_CHAT_IMAGE_BYTES;
  const earlier = photoEdits.get(photo);
  const file = picture(asJpeg ? "image/jpeg" : "image/png").then(async (made) => {
    if (!made) return earlier ? resultOf(earlier) : photo;
    if (made instanceof File) return made;
    const { type } = made;
    let edited = new File([made], name.replace(/\.[^.]*$/, "") + (type === "image/jpeg" ? ".jpg" : type.replace("image/", ".")), { type });
    if (made.size > limit || (asJpeg && type !== "image/jpeg")) edited = await normalizeChatImage(edited, "image/jpeg");
    if (edited.size > limit) throw new Error("The converted image is over the 10 MB limit for MCP tools.");
    if (!original) editedPhotos.add(edited);
    if (sentPhotos.has(photo)) sentPhotos.add(edited);
    return edited;
  });
  const edit: PhotoEdit = {
    id,
    toolOnly: mcpToolOnly,
    file,
    otherwise: earlier ? resultOf(earlier).catch(() => earlier.otherwise) : Promise.resolve(photo),
  };
  photoEdits.set(photo, edit);
  const newest = () => photoEdits.get(photo) === edit;
  const place = async () => {
    if (attachment) await composer().addAttachment(photo);
    await file;
    const edited = await resultOf(edit);
    if (waiting()) return true;
    const there = draftFileNow(photo);
    if (there === photo && newest()) await replaceDraftFile(photo, edited);
    return there !== undefined;
  };
  const placed = place().finally(() => newest() && photoEdits.delete(photo));
  placed.catch(() => undefined);
  await resultOf(edit);
  return placed;
}

export async function catchUpPhoto(composer: () => PhotoComposer, { id, file, mcpToolOnly }: WaitingPhoto): Promise<void> {
  const now = file && draftFileNow(file);
  if (!now) return;
  const edit = photoEdits.get(now);
  if (edit && !edit.ready) {
    Object.assign(edit, { id, toolOnly: Boolean(mcpToolOnly) });
    await composer().addAttachment(now);
  } else if (now !== file) await replacePhoto(composer, id, async () => file, { picture: async () => now });
}
