// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatPreferencesStore } from "@/features/chat";
import { useMessagePartTextSafe } from "./stale-safe-scopes";
import { TypedMarkdown } from "./typed-markdown";

/** A pasted log or file this long is not prose, and parsing it would hold up opening the chat. */
const MAX_FORMATTED_CHARS = 50_000;

function SentMessageText() {
  const { text } = useMessagePartTextSafe();
  if (text.length > MAX_FORMATTED_CHARS) return <p className="whitespace-pre-wrap">{text}</p>;
  return <TypedMarkdown text={text} sent={true} />;
}

const FORMATTED_PARTS = { Text: SentMessageText };

/** Sent messages follow "Formatted preview while typing": what the preview showed is what the chat keeps. */
export function useSentMessageParts(): typeof FORMATTED_PARTS | undefined {
  return useChatPreferencesStore((s) => (s.plainTextComposer ? undefined : FORMATTED_PARTS));
}
