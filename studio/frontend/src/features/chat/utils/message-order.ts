// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ParentLinkedMessage = {
  id: string;
  parentId?: string | null;
  createdAt?: number;
  role?: string;
};

const ROLE_ORDER: Record<string, number> = { system: 0, user: 1, assistant: 2 };

// A null parent is a root only after a recorded parent; earlier it chains.
export function createParentResolver(): (
  message: ParentLinkedMessage,
) => string | null {
  let previousId: string | null = null;
  let sawRecordedParent = false;
  return (message) => {
    const inferred =
      message.parentId === undefined ||
      (message.parentId === null && !sawRecordedParent);
    const parentId = inferred ? previousId : message.parentId;
    if (message.parentId != null) {
      sawRecordedParent = true;
    }
    previousId = message.id;
    return parentId ?? null;
  };
}

// assistant-ui import requires parents first, even when edited timestamps place replies earlier.
export function orderParentsFirst<
  T extends {
    id: string;
    parentId?: string | null;
  },
>(messages: readonly T[]): T[] {
  const byId = new Map(messages.map((message) => [message.id, message]));
  const seen = new Set<string>();
  const ordered: T[] = [];
  for (const message of messages) {
    if (seen.has(message.id)) continue;
    const stack: { message: T; emit: boolean }[] = [{ message, emit: false }];
    while (stack.length > 0) {
      const current = stack.pop();
      if (!current) break;
      if (current.emit) {
        ordered.push(current.message);
        continue;
      }
      if (seen.has(current.message.id)) continue;
      seen.add(current.message.id);
      stack.push({ message: current.message, emit: true });
      const parent = current.message.parentId
        ? byId.get(current.message.parentId)
        : undefined;
      if (parent && !seen.has(parent.id)) {
        stack.push({ message: parent, emit: false });
      }
    }
  }
  return ordered;
}

/** assistant-ui refuses a whole chat over one link to a lost message or a loop, so such a link moves
 *  to the row before it. Rows come sorted; the same array comes back when nothing is broken. */
export function relinkLostParents<T extends ParentLinkedMessage>(messages: T[]): T[] {
  const placed = new Set<string>();
  // Per lost parent, so replies to the same lost prompt stay siblings.
  const standIns = new Map<string, string | null>();
  const relinked = new Map<string, string | null>();
  let previousId: string | null = null;
  for (const { id, parentId } of orderParentsFirst(messages)) {
    if (parentId != null && !placed.has(parentId)) {
      if (!standIns.has(parentId)) standIns.set(parentId, previousId);
      relinked.set(id, standIns.get(parentId) ?? null);
    }
    placed.add(id);
    previousId = id;
  }
  if (relinked.size === 0) return messages;
  return messages.map((message) =>
    relinked.has(message.id) ? { ...message, parentId: relinked.get(message.id) } : message,
  );
}

export function compareStoredMessages(
  a: ParentLinkedMessage,
  b: ParentLinkedMessage,
): number {
  const createdAtDelta = (a.createdAt ?? 0) - (b.createdAt ?? 0);
  if (createdAtDelta !== 0) {
    return createdAtDelta;
  }
  const roleDelta =
    (ROLE_ORDER[a.role ?? ""] ?? 99) - (ROLE_ORDER[b.role ?? ""] ?? 99);
  if (roleDelta !== 0) {
    return roleDelta;
  }
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}

export function orderBySelectedBranch<T extends ParentLinkedMessage>(
  messages: T[],
  headId?: string | null,
): T[] {
  const sorted = messages.slice().sort(compareStoredMessages);

  const byId = new Map<string, T>();
  const parentOf = new Map<string, string | null>();
  const resolveParent = createParentResolver();
  for (const message of sorted) {
    byId.set(message.id, message);
    parentOf.set(message.id, resolveParent(message));
  }

  const chain: T[] = [];
  const seen = new Set<string>();
  // undefined follows the newest message; null is a live branch with nothing saved yet.
  let currentId: string | null =
    headId === undefined ? (sorted.at(-1)?.id ?? null) : headId;
  while (currentId != null && !seen.has(currentId)) {
    seen.add(currentId);
    const message = byId.get(currentId);
    if (!message) {
      break;
    }
    chain.push(message);
    currentId = parentOf.get(currentId) ?? null;
  }
  return chain.reverse();
}

// remote turns can extend a saved head; use the newest leaf because assistant-ui drops descendants.
export function resolveSavedBranchHead<T extends ParentLinkedMessage>(
  messages: T[],
  savedHeadId: string | null | undefined,
  options: { explicitParents?: boolean } = {},
): string | undefined {
  if (!savedHeadId) return undefined;
  const sorted = messages.slice().sort(compareStoredMessages);
  // Runtime links are already normalized; legacy inference would chain sibling roots.
  const resolveParent = options.explicitParents
    ? (message: T) => message.parentId ?? null
    : createParentResolver();
  const children = new Map<string, string[]>();
  const order = new Map<string, number>();
  sorted.forEach((message, index) => {
    order.set(message.id, index);
    const parentId = resolveParent(message);
    if (parentId == null) return;
    const siblings = children.get(parentId) ?? [];
    siblings.push(message.id);
    children.set(parentId, siblings);
  });
  if (!order.has(savedHeadId)) return undefined;
  let headId = savedHeadId;
  let headOrder = -1;
  const seen = new Set<string>();
  const pending = [savedHeadId];
  while (pending.length > 0) {
    const id = pending.pop()!;
    if (seen.has(id)) continue;
    seen.add(id);
    const below = children.get(id);
    if (below?.length) {
      pending.push(...below);
    } else if ((order.get(id) ?? -1) > headOrder) {
      headId = id;
      headOrder = order.get(id) ?? -1;
    }
  }
  return headId;
}

// follow the newest parent chain because response slots can predate the next user message.
export function orderByParentChain<T extends ParentLinkedMessage>(
  messages: T[],
  options: { includeSiblings?: boolean; headId?: string | null } = {},
): T[] {
  const { includeSiblings = true, headId } = options;
  if (!includeSiblings) {
    return orderBySelectedBranch(messages, headId);
  }
  const byId = new Map<string, T>(
    messages.map((message) => [message.id, message]),
  );
  const childrenOf = new Map<string | null, T[]>();
  for (const message of messages) {
    const parentId = message.parentId ?? null;
    const children = childrenOf.get(parentId) ?? [];
    children.push(message);
    childrenOf.set(parentId, children);
  }

  const result: T[] = [];
  let currentId: string | null = null;
  while (childrenOf.has(currentId)) {
    const children: T[] = childrenOf.get(currentId) ?? [];
    const next: T = children.reduce((latest: T, candidate: T) =>
      (latest.createdAt ?? 0) >= (candidate.createdAt ?? 0)
        ? latest
        : candidate,
    );
    result.push(next);
    currentId = next.id;
    byId.delete(next.id);
  }

  for (const message of byId.values()) {
    result.push(message);
  }
  return result;
}
