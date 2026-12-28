// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TrainPage = "image" | "video";
interface Named {
  name: string;
  is_video?: boolean;
}

export const FIRST_FAMILY: Record<TrainPage, string> = {
  image: "flux.1",
  video: "ltx-2.5",
};

export function offeredFamilies<T extends Named>(
  page: TrainPage,
  families: readonly T[],
  selected: string,
): readonly T[] {
  if (page === "image" || !families.some((family) => family.is_video)) return families;
  return families.filter((family) => family.is_video || family.name === selected);
}

/** Other families refuse sets with clips. */
export const trainsOnClips = (name: string): boolean => name === "minimax-h3";
