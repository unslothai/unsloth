// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  blobToDataUrl,
  fitImageDataUrl,
  MAX_UPLOAD_IMAGE_SIDE,
} from "@/lib/image-fit";
import { urlToBlob } from "@/lib/native-files";
import { DATASET_IMAGE_EXTS } from "./dataset-files";

function longestSide(file: File): Promise<number> {
  const url = URL.createObjectURL(file);
  return new Promise<number>((resolve) => {
    const image = new Image();
    image.onload = () =>
      resolve(Math.max(image.naturalWidth, image.naturalHeight));
    // The server says what is wrong with it.
    image.onerror = () => resolve(0);
    image.src = url;
  }).finally(() => URL.revokeObjectURL(url));
}

/** The server refuses a whole upload for one photo over its limit. */
export async function fitDatasetPhotos(
  files: File[],
  measure: (file: File) => Promise<number> = longestSide,
  fit: (file: File, maxSide: number) => Promise<string> = async (
    file,
    maxSide,
  ) => fitImageDataUrl(await blobToDataUrl(file), maxSide),
): Promise<{ files: File[]; resized: number }> {
  let resized = 0;
  const fitted: File[] = [];
  for (const file of files) {
    const isPhoto = DATASET_IMAGE_EXTS.some((ext) =>
      file.name.toLowerCase().endsWith(ext),
    );
    if (!isPhoto || (await measure(file)) <= MAX_UPLOAD_IMAGE_SIDE) {
      fitted.push(file);
      continue;
    }
    const blob = await urlToBlob(await fit(file, MAX_UPLOAD_IMAGE_SIDE));
    fitted.push(
      new File([blob], file.name, {
        type: blob.type,
        lastModified: file.lastModified,
      }),
    );
    resized += 1;
  }
  return { files: fitted, resized };
}
