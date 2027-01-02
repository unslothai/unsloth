// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import { ggufVariantsMatch, withoutNamedQuant } from "@/features/hub/lib/model-identity";
import { isExternalModelId } from "../external-providers";
import { loadedModelParams, useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ThreadRecord } from "../types";
import { persistChatModelSelection } from "./chat-model-selection-persistence";

export type LocalPick = {
  id: string;
  ggufVariant: string | null;
  threadId: string | null;
  at: number;
  intent: number;
  state: "loading" | "loaded" | "failed";
};

const loadedRuntimes = new WeakMap<LocalPick, ChatRuntime>();

export function runtimeForPick(pick: LocalPick): ChatRuntime | undefined {
  return loadedRuntimes.get(pick);
}

export async function trackLocalPick(
  { id, ggufVariant, adoptOnly }: { id: string; ggufVariant?: string; adoptOnly?: boolean },
  load: () => Promise<void>,
  freshClick = false,
  active?: () => boolean,
): Promise<void> {
  if (!id || adoptOnly) return load();
  const before = useChatRuntimeStore.getState();
  const modelId = withoutNamedQuant(id, ggufVariant);
  const clicked = before.localPick;
  const sameClick =
    !freshClick && clicked?.state === "loading" && clicked.id === modelId && clicked.ggufVariant === (ggufVariant ?? null);
  const pick: LocalPick = {
    id: modelId,
    ggufVariant: ggufVariant ?? null,
    threadId: before.activeThreadId,
    at: Date.now(),
    intent: persistChatModelSelection.intent(),
    state: "loading",
    ...(sameClick && clicked),
  };
  const isModel = (checkpoint: string) => checkpoint === id || checkpoint === pick.id;
  const switchesQuant =
    ggufVariant && isModel(before.params.checkpoint) && !ggufVariantsMatch(ggufVariant, before.activeGgufVariant);
  const isSelected = ({ params, activeGgufVariant }: Pick<ChatRuntime, "params" | "activeGgufVariant">) =>
    isModel(params.checkpoint) && !(switchesQuant && activeGgufVariant === before.activeGgufVariant);
  useChatRuntimeStore.setState({ localPick: pick });
  const loaded: LocalPick = { ...pick, state: "loaded" };
  const remember = (state: ChatRuntime) => {
    loadedRuntimes.set(loaded, { ...state, localPick: loaded, params: loadedModelParams(state.params) });
    return loaded;
  };
  // The page can restore another chat's model before attachment preparation finishes.
  const unsubscribe = useChatRuntimeStore.subscribe((state) => {
    if (active && !active()) return;
    if ((state.localPick !== pick && state.localPick !== loaded) || !isSelected(state)) return;
    remember(state);
    if (state.localPick === pick) useChatRuntimeStore.setState({ localPick: loaded });
  });
  try {
    await load();
  } finally {
    unsubscribe();
    useChatRuntimeStore.setState((state) => {
      const { localPick, loadingModelPick } = state;
      if (active && !active() && (localPick === pick || localPick === loaded)) return { localPick: null };
      if (localPick !== pick) return {};
      const gaveWay = loadingModelPick !== null && loadingModelPick === before.loadingModelPick;
      if (gaveWay) return { localPick: before.localPick };
      return { localPick: isSelected(state) ? remember(state) : { ...pick, state: "failed" } };
    });
  }
}

export function endLocalPick(): void {
  useChatRuntimeStore.setState(({ localPick }) =>
    localPick?.state === "loading" ? { localPick: { ...localPick, state: "failed" } } : {},
  );
}

type ChatRuntime = ReturnType<typeof useChatRuntimeStore.getState>;
type ChatId = string | null | undefined;

export function awaitsLocalPick({ localPick, params }: Pick<ChatRuntime, "localPick" | "params">): boolean {
  return localPick?.state === "loading" && isExternalModelId(params.checkpoint);
}

type Chat = Pick<ThreadRecord, "createdAt" | "modelId"> | null | undefined;

/** A temporary chat has no saved row, so what it used last says whose it is. */
export function unsavedChat(threadId: ChatId, claim: Chat, besideNewChat: boolean): Chat {
  const last = threadId ? persistChatModelSelection.supersededBy(threadId, 0) : null;
  return last ? { modelId: last.modelId, createdAt: besideNewChat ? Number.POSITIVE_INFINITY : 0 } : claim;
}

function pickedIn(pick: LocalPick, chatIds: readonly ChatId[], chat: Chat): boolean {
  return pick.threadId === null ? !chat || chat.createdAt >= pick.at : chatIds.includes(pick.threadId);
}

export function keepsConnectedModel(
  { localPick, params }: Pick<ChatRuntime, "localPick" | "params">,
  chatIds: readonly ChatId[],
  chat: Chat,
): boolean {
  return (
    localPick?.state === "loading" &&
    isExternalModelId(params.checkpoint) &&
    isExternalModelId(chat?.modelId) &&
    !pickedIn(localPick, chatIds, chat)
  );
}

export function afterModelWait({
  pick,
  selectedAtSend,
  waited,
  chatIds,
  chat,
}: {
  pick: LocalPick | null;
  selectedAtSend: string;
  waited: boolean;
  chatIds: readonly ChatId[];
  chat: Chat;
}): { mayUseConnected: boolean; pickMissed: boolean } {
  const connectedAtSend = isExternalModelId(selectedAtSend);
  if (!pick) return { mayUseConnected: connectedAtSend, pickMissed: false };
  const connectedPicked = chatIds.some(
    (id) => id && isExternalModelId(persistChatModelSelection.supersededBy(id, pick.intent)?.modelId),
  );
  const pickedHere = pickedIn(pick, chatIds, chat);
  return {
    mayUseConnected: connectedPicked || (!pickedHere && isExternalModelId(chat?.modelId)),
    pickMissed:
      pick.state === "failed" &&
      pickedHere &&
      !connectedPicked &&
      (connectedAtSend || (waited && selectedAtSend !== "")),
  };
}
