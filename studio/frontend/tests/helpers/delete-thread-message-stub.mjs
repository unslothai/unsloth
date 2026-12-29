// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const unexpected = (name) => () => {
  throw new Error(`${name} must not be called when remoteId is undefined`);
};

export const listChatMessages = unexpected("listChatMessages");
export const getChatMessage = unexpected("getChatMessage");
export const isLongChat = unexpected("isLongChat");
export const ensureStoredChatThread = unexpected("ensureStoredChatThread");
export const isThreadIncognito = unexpected("isThreadIncognito");
export const syncStoredChatMessages = unexpected("syncStoredChatMessages");
export const saveStoredChatMessage = unexpected("saveStoredChatMessage");

export class ChatMessagesMissingError extends Error {}
