// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// {{$time}} and {{$now}} resolve to the second, so a system prompt that uses one differs on every
// message. The prompt is the head of the request: the server's cached prefix stops matching there
// and the whole chat is processed again each turn. {{$date}} only changes at midnight.

const VOLATILE_VARIABLES = ["$time", "$now"] as const;

/** Same spacing rules as the substitution in chat-adapter.ts: `{{$time}}` and `{{ $time }}`. */
const VARIABLE_PATTERN = /{{\s*([a-zA-Z_$][a-zA-Z0-9_$.-]*)\s*}}/g;

/** The built-in variables in `prompt` that change on every message, as tokens, in a fixed order. */
export function volatilePromptVariables(prompt: string): string[] {
  const used = new Set<string>();
  for (const match of prompt.matchAll(VARIABLE_PATTERN)) {
    used.add(match[1]);
  }
  return VOLATILE_VARIABLES.filter((name) => used.has(name)).map(
    (name) => `{{${name}}}`,
  );
}

export function isVolatilePromptVariable(token: string): boolean {
  return volatilePromptVariables(token).length > 0;
}
