// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type LanguagePair = [string, string];

export type SamplingSetting = "temperature" | "topP";

export const SAMPLING_RANGE: Record<
  SamplingSetting,
  { min: number; max: number; step: number; digits: number }
> = {
  temperature: { min: 0, max: 2, step: 0.05, digits: 2 },
  topP: { min: 0, max: 1, step: 0.05, digits: 2 },
};

/** null (the model's own default) for anything that is not a number in range. */
export function parseSampling(
  value: unknown,
  setting: SamplingSetting,
): number | null {
  const { min, max } = SAMPLING_RANGE[setting];
  return typeof value === "number" &&
    Number.isFinite(value) &&
    value >= min &&
    value <= max
    ? value
    : null;
}

/** The pair's other language when the text is in one of them, else null.
 * A pair the model cannot translate both ways does nothing, rather than landing on a fallback. */
export function bidirectionalTarget(
  pair: LanguagePair,
  detected: string | null,
  translates: (code: string) => boolean = () => true,
): string | null {
  if (!detected || pair[0] === pair[1] || !pair.every(translates)) return null;
  if (detected === pair[0]) return pair[1];
  if (detected === pair[1]) return pair[0];
  return null;
}

/** Picking the other side's language swaps the two, so the pair never holds one language twice. */
export function withPairLanguage(
  pair: LanguagePair,
  index: 0 | 1,
  code: string,
): LanguagePair {
  const next: LanguagePair = [...pair];
  if (next[1 - index] === code) next[1 - index] = next[index];
  next[index] = code;
  return next;
}

type Scroller = Pick<
  HTMLElement,
  "scrollTop" | "scrollHeight" | "clientHeight"
>;

/** The same fraction of the way down, so texts of different lengths stay level. */
export function syncedScrollTop(from: Scroller, to: Scroller): number {
  const range = from.scrollHeight - from.clientHeight;
  const ratio = range > 0 ? from.scrollTop / range : 0;
  return ratio * Math.max(0, to.scrollHeight - to.clientHeight);
}
