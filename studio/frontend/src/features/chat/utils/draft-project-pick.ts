// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A project page swaps its nonce after mount.
let pick: { projectId: string; nonce?: string } | null = null;

export function carryDraftToProject(projectId: string, nonce?: string): void {
  pick = { projectId, nonce };
}

export function carryDraftToNewChat(nonce: string): void {
  pick = { projectId: "", nonce };
}

export function settleCarriedDraft(projectId: string, nonce: string): void {
  if (pick?.projectId === projectId) pick.nonce = nonce;
}

export function isCarriedDraftChat(chatKey: string): boolean {
  return (
    pick !== null &&
    (chatKey === `single:${pick.nonce}` || chatKey.startsWith(`project:${pick.projectId}:`))
  );
}

export function takeCarriedDraft(
  projectId: string | null | undefined,
  nonce: string,
): boolean {
  if (pick === null) return false;
  const settled = pick.nonce !== undefined;
  const taken = settled ? pick.nonce === nonce : pick.projectId === projectId;
  if (settled || !taken) pick = null;
  return taken;
}
