// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";

/** The claw conversation a Thread renders, set by ClawStage; null for an ordinary chat. */
export interface ClawThread {
  threadId: string;
  /** The claw's current conversation (a past one or a job run is read only). */
  current: boolean;
  readOnly: boolean;
  /** The claw's name, from IDENTITY.md. */
  name: string;
  running: boolean;
}

export const ClawThreadContext = createContext<ClawThread | null>(null);

export function useClawThread(): ClawThread | null {
  return useContext(ClawThreadContext);
}

export function useInClawThread(): boolean {
  return useContext(ClawThreadContext) !== null;
}

/** Which chat surface the persistent ChatPage shows: Chat, or the Claw window. */
export type ChatSurface = "chat" | "claw";

export const ChatSurfaceContext = createContext<ChatSurface>("chat");

export function useChatSurface(): ChatSurface {
  return useContext(ChatSurfaceContext);
}
