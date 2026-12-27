// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n";
import { notifyGalleryChanged } from "@/lib/gallery-flags";
import { toast } from "@/lib/toast";
import { type GalleryImage, deleteGalleryImage, fetchGalleryBlob, getUnfinishedImages } from "../api";
import { cutKeyBackground, erasedFrom, extendedFrom, openPicture, originalUrl, toPng } from "./edit-canvas";
import { KEY_COLORS } from "./edit-geometry";
import { NothingDrawn, deliver, originalOf, saveCopy } from "./edit-job";
import type { EditSource } from "./edit-models";
import { type UnfinishedEdit, editsToFinish, forgetEdit } from "./edit-unfinished";

/** The step the page does itself: the finished picture takes the place of the model's own. */
export async function lastStep(
  made: GalleryImage,
  source: HTMLCanvasElement,
  { name, step }: Pick<UnfinishedEdit, "name" | "step">,
  from: EditSource,
  goOn: () => void | Promise<void>,
): Promise<GalleryImage> {
  const drawn = await openPicture(await fetchGalleryBlob(made.url));
  const done =
    step.tool === "erase"
      ? erasedFrom(source, drawn, step.strokes)
      : step.tool === "extend"
        ? extendedFrom(source, drawn, step.box)
        : cutKeyBackground(source, drawn, KEY_COLORS[step.color]);
  if (!done) {
    if (step.tool === "extend") throw new NothingDrawn(translate("imageEdit.extendFailed"));
    throw new Error(translate("imageEdit.cutoutFailed"));
  }
  const image = toPng(done.picture);
  await goOn();
  const kept = await saveCopy({ image, workflow: step.tool === "extend" ? "resize" : step.tool, prompt: name, from });
  await deleteGalleryImage(made.id).catch(() => undefined);
  if (done.redrawn) toast.info(translate("imageEdit.redrawn"));
  return kept;
}

const LOOK_MS = 3000;
const LOOK_FOR_MS = 30 * 60 * 1000;

async function madeFor({ key, at }: UnfinishedEdit): Promise<GalleryImage | null> {
  while (Date.now() - at < LOOK_FOR_MS) {
    const made = await getUnfinishedImages(key).catch(() => []);
    if (made[0]) return made[0];
    await new Promise((resolve) => setTimeout(resolve, LOOK_MS));
  }
  return null;
}

async function finishLater(edit: UnfinishedEdit): Promise<void> {
  const made = await madeFor(edit);
  const original = made && (await originalOf(made)?.());
  if (!made || !original) return;
  const source = await openPicture(original);
  const { galleryId } = edit.from;
  const kept = await lastStep(
    made,
    source,
    edit,
    { ...edit.from, original: galleryId ? undefined : await originalUrl(original, source) },
    async () => {
      // Deleted meanwhile, or finished by another tab.
      if ((await getUnfinishedImages(edit.key)).length === 0) throw new Error("gone");
    },
  );
  notifyGalleryChanged("images");
  deliver(`image:${galleryId}`, kept);
}

/** Picks up what a reload interrupted. What cannot be finished stays in the gallery, marked as not finished. */
export function finishEarlierEdits(): void {
  for (const edit of editsToFinish())
    void finishLater(edit)
      .catch(() => undefined)
      .finally(() => forgetEdit(edit.key));
}
