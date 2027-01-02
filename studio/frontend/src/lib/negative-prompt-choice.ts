// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** null: untouched, the model's own text applies. "": the user wants none. */
export type NegativeChoice = string | null;

export function shownNegative(choice: NegativeChoice, modelText: string): string {
  return choice ?? modelText;
}

/** modelText: what the field shows now. familyText: what it shows once guidance is on again. */
export function editedNegative(value: string, modelText: string, familyText = modelText): NegativeChoice {
  if (!value && familyText) return "";
  return value === modelText ? null : value;
}

export function storedNegative(choice: NegativeChoice): { negativePrompt: string; negativeCleared: true | null } {
  return { negativePrompt: choice ?? "", negativeCleared: choice === "" ? true : null };
}

/** Recipes stored before negativeCleared existed read as untouched. */
export function negativeFromStored(stored: {
  negativePrompt: string;
  negativeCleared?: boolean | null;
}): NegativeChoice {
  return stored.negativePrompt || (stored.negativeCleared ? "" : null);
}

/** A guided picture or clip without a recorded text was made with none. */
export function negativeFromRecord(recorded: string | null | undefined, guided: boolean): NegativeChoice {
  return recorded ?? (guided ? "" : null);
}

/** undefined leaves the text to the server, which knows the model that runs. */
export function requestedNegative(choice: NegativeChoice): string | undefined {
  return choice === null ? undefined : choice.trim();
}
