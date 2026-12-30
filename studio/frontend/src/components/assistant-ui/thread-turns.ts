// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isHiddenRoleplayTurn } from "../../features/characters/meta.ts";

export type TurnMessage = {
  readonly id: string;
  readonly role: string;
  readonly metadata?: unknown;
};

/** A character chat's hidden turns open nothing: they have no row to jump to. */
export function opensTurn(message: TurnMessage): boolean {
  return message.role === "user" && !isHiddenRoleplayTurn(message);
}

export interface ThreadTurns {
  readonly openerIds: readonly string[];
  readonly signature: string;
  readonly turnAt: Int32Array;
}

// Selectors run on every store write, so share one O(n) pass.
const turnsByMessages = new WeakMap<object, ThreadTurns>();

export function threadTurns(messages: readonly TurnMessage[]): ThreadTurns {
  const known = turnsByMessages.get(messages);
  if (known) {
    return known;
  }
  const openerIds: string[] = [];
  const turnAt = new Int32Array(messages.length);
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index];
    if (opensTurn(message)) {
      openerIds.push(message.id);
    }
    turnAt[index] = openerIds.length;
  }
  const turns = { openerIds, signature: openerIds.join("\n"), turnAt };
  turnsByMessages.set(messages, turns);
  return turns;
}

export function turnNumberAt(
  messages: readonly TurnMessage[],
  index: number,
): number {
  return threadTurns(messages).turnAt[index] ?? 0;
}

export function turnOpenerIdAt(
  messages: readonly TurnMessage[],
  index: number,
): string | undefined {
  const turns = threadTurns(messages);
  const turn = turns.turnAt[index] ?? 0;
  return turn > 0 ? turns.openerIds[turn - 1] : undefined;
}
