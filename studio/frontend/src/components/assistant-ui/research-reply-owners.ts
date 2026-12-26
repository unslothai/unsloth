// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ExportedReplyItem = {
  parentId: string | null;
  message: { metadata?: unknown };
};

const ownersByRevision = new WeakMap<object, ReadonlySet<string>>();

/** Caller must change revision whenever the repository could; exportItems runs at most once per revision. */
export function researchReplyOwners(
  revision: object,
  exportItems: () => readonly ExportedReplyItem[],
  isResearchReply: (metadata: unknown) => boolean,
): ReadonlySet<string> {
  const known = ownersByRevision.get(revision);
  if (known) {
    return known;
  }
  const owners = new Set<string>();
  for (const { parentId, message } of exportItems()) {
    if (parentId !== null && isResearchReply(message.metadata)) {
      owners.add(parentId);
    }
  }
  ownersByRevision.set(revision, owners);
  return owners;
}
