// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { findTranslateLanguage } from "./languages.ts";

export function interpreterLanguage(tag: string): string | null {
  const [language, ...subtags] = tag.toLowerCase().split("-");
  let code = language === "fil" ? "tl" : language;
  if (
    language === "zh" &&
    (subtags.includes("hant") ||
      (!subtags.includes("hans") &&
        subtags.some((part) => part === "tw" || part === "hk" || part === "mo")))
  ) {
    code = "zh-Hant";
  }
  return findTranslateLanguage(code)?.code ?? null;
}

export function resolveInterpreterDirection(
  defaultLanguage: string,
  detectedLanguage: string | null,
  otherLanguage: string | null,
): { from: string; target: string; otherLanguage: string } | null {
  if (!detectedLanguage) return null;
  if (detectedLanguage !== defaultLanguage) {
    return {
      from: detectedLanguage,
      target: defaultLanguage,
      otherLanguage: detectedLanguage,
    };
  }
  if (!otherLanguage || otherLanguage === defaultLanguage) return null;
  return { from: defaultLanguage, target: otherLanguage, otherLanguage };
}
