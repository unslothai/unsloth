// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type TranslationKey, translate } from "@/i18n";
import { TokenLimitError } from "./store";

const MESSAGES: Record<number, TranslationKey> = {
  403: "tokenLimit.correctPassword",
  429: "tokenLimit.tooManyTries",
};

export function tokenLimitErrorText(error: unknown): string {
  const key = error instanceof TokenLimitError && MESSAGES[error.status];
  return translate(key || "tokenLimit.failed");
}
