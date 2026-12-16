// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Runs a character's translation: picks a model that is already there, calls the Translate
// feature's runner, and writes the result back through the character API.

// The Translate feature's index is its lazily routed page, which would pull the whole translator
// into the characters chunk. This uses only the runner, the model table and the language table.
// eslint-disable-next-line no-restricted-imports -- leaf import; the page barrel is the lazy route.
import { CHAT_TRANSLATE_MODEL, dedicatedTranslateModel, type TranslateModelId } from "@/features/translate/models";
// eslint-disable-next-line no-restricted-imports -- leaf import; the page barrel is the lazy route.
import { findTranslateLanguage } from "@/features/translate/languages";
// eslint-disable-next-line no-restricted-imports -- leaf import; the page barrel is the lazy route.
import {
  TranslateRunError,
  runTextListTranslation,
  translateModelDownloaded,
} from "@/features/translate/translate-runner";
// eslint-disable-next-line no-restricted-imports -- leaf import; the page barrel is the lazy route.
import { useTranslateStore } from "@/features/translate/translate-store";
import { useCharactersStore } from "./store";
import { updateCharacter } from "./api";
import {
  applyTranslations,
  collectTexts,
  originalSnapshot,
  restorePatch,
  targetLanguageFor,
  translationSource,
} from "./translate-settings";
import type { Character } from "./types";

/** Why a translation could not run. */
export type TranslateSettingsFailure =
  | "unsupportedLanguage"
  | "noModel"
  | "failed";

/** The model to translate with, given what is already on disk.
 *
 *  A dedicated translation model is only used when its files are already there: this feature
 *  never downloads anything, because a menu click should not start a multi-gigabyte download on
 *  a connection or a disk the user did not choose to spend. Otherwise Chat's own model does it,
 *  which downloads nothing at all. */
async function modelFor(signal: AbortSignal): Promise<TranslateModelId> {
  const { modelId } = useTranslateStore.getState().prefs;
  const dedicated = dedicatedTranslateModel(modelId);
  if (!dedicated) return CHAT_TRANSLATE_MODEL;
  try {
    const onDisk = await translateModelDownloaded(dedicated, signal, { remote: false });
    return onDisk === true ? modelId : CHAT_TRANSLATE_MODEL;
  } catch {
    return CHAT_TRANSLATE_MODEL;
  }
}

/** Translates the character's settings into `locale` and saves them.
 *
 *  Resolves the saved character, or null with the reason it could not run. The original settings
 *  are captured in the same write as the translation, so a failure part-way through never leaves
 *  a character with a translation and no way back. */
export async function translateCharacterSettings(
  character: Character,
  locale: string,
  options: { signal?: AbortSignal; onPhase?: (phase: string) => void } = {},
): Promise<{ character: Character } | { failure: TranslateSettingsFailure }> {
  const code = targetLanguageFor(locale);
  const language = code ? findTranslateLanguage(code) : undefined;
  if (!code || !language) return { failure: "unsupportedLanguage" };

  const signal = options.signal ?? new AbortController().signal;
  const source = translationSource(character);
  const texts = collectTexts(source);
  if (texts.length === 0) {
    // Nothing to translate is not a failure: the card is already empty where it matters.
    return { character };
  }

  let modelId: TranslateModelId;
  try {
    modelId = await modelFor(signal);
  } catch {
    return { failure: "noModel" };
  }

  let translated: string[];
  try {
    translated = await runTextListTranslation({
      texts,
      prompt: {
        sourceName: null,
        targetName: language.name,
        mode: "semantic",
        tone: "default",
        custom: null,
        keepNames: true,
        sourceCode: null,
      },
      modelId,
      custom: null,
      signal,
      onPhase: (phase) => options.onPhase?.(phase.kind),
    });
  } catch (error) {
    return { failure: error instanceof TranslateRunError && error.code === "noChatModel" ? "noModel" : "failed" };
  }

  const patch = applyTranslations(source, texts, translated);
  // Only the first translation captures the original; a later one must not overwrite it with a
  // translation, or restoring would return to a translation instead of to the original.
  const capture = character.translateOriginal ? {} : { translateOriginal: originalSnapshot(character) };
  try {
    const saved = await updateCharacter(character.id, { ...patch, ...capture });
    useCharactersStore.getState().upsert(saved);
    return { character: saved };
  } catch {
    return { failure: "failed" };
  }
}

/** Puts the captured original settings back. */
export async function restoreCharacterSettings(
  character: Character,
): Promise<{ character: Character } | { failure: TranslateSettingsFailure }> {
  try {
    const saved = await updateCharacter(character.id, restorePatch(character));
    useCharactersStore.getState().upsert(saved);
    return { character: saved };
  } catch {
    return { failure: "failed" };
  }
}
