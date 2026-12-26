// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Node tests need .ts import extensions.

import { enStartup } from "./en/startup.ts";
import type { MessageTree } from "./types.ts";

type MutableTree = { [key: string]: string | MutableTree };

export function mergeMessageTrees<A extends MessageTree, B extends MessageTree>(
  base: A,
  extra: B,
  path = "",
): A & B {
  const out: MutableTree = { ...base };
  for (const [key, value] of Object.entries(extra)) {
    const previous = Object.hasOwn(out, key) ? out[key] : undefined;
    const at = path ? `${path}.${key}` : key;
    if (previous === undefined) {
      out[key] = value;
    } else if (typeof previous === "object" && typeof value === "object") {
      out[key] = mergeMessageTrees(previous, value, at);
    } else {
      throw new Error(`English catalog parts both define "${at}".`);
    }
  }
  return out as A & B;
}

// Lazy because of import cycles.
let current: MessageTree | undefined;
const pending: MessageTree[] = [];
const added = new Set<MessageTree>();

export function currentEnglishMessages(): MessageTree {
  current ??= enStartup;
  while (pending.length > 0) {
    current = mergeMessageTrees(current, pending[0] as MessageTree);
    pending.shift();
  }
  return current;
}

export function addEnglishMessages(part: MessageTree): void {
  if (added.has(part)) {
    return;
  }
  added.add(part);
  pending.push(part);
}
