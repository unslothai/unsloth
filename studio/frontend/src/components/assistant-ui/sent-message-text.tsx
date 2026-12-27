// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMessagePartTextSafe } from "./stale-safe-scopes";
import { TypedMarkdown } from "./typed-markdown";

const MAX_FORMATTED_CHARS = 50_000;

export function SentMessageText() {
  const { text } = useMessagePartTextSafe();
  if (text.length > MAX_FORMATTED_CHARS) return <p className="whitespace-pre-wrap">{text}</p>;
  return <TypedMarkdown text={text} sent />;
}
