// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";

export interface ClawThread {
  threadId: string;
  current: boolean;
  readOnly: boolean;
  name: string;
  running: boolean;
  bubbles: boolean;
}

export const ClawThreadContext = createContext<ClawThread | null>(null);

export function useClawThread(): ClawThread | null {
  return useContext(ClawThreadContext);
}

export function useInClawThread(): boolean {
  return useContext(ClawThreadContext) !== null;
}

export function useClawBubbles(): boolean {
  return useContext(ClawThreadContext)?.bubbles ?? false;
}

export type ChatSurface = "chat" | "claw";

export const ChatSurfaceContext = createContext<ChatSurface>("chat");

export function useChatSurface(): ChatSurface {
  return useContext(ChatSurfaceContext);
}
