// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { chatKeyOfThread, useBrowserStore } from "@/features/browser";
import { onChatAdopted } from "@/features/browser/store";
// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import { servedCheckpoint } from "@/features/hub/lib/model-identity";
import { useT } from "@/i18n";
import { accountDatabaseName } from "@/lib/account-transition";
import { useAui } from "@assistant-ui/react";
import {
  ArrowUp02Icon,
  BubbleChatIcon,
  Delete02Icon,
  StopIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { create } from "zustand";
import { streamChatCompletions } from "../api/chat-api";
import { useChatArtifactsStore } from "../artifacts/store";
import { isExternalModelId } from "../external-providers";
import {
  type SideTurn,
  parseSideChats,
  serializeSideChats,
  sideChatBody,
  sideChatHistory,
  sideChatMessages,
  visibleAnswer,
} from "../lib/side-chat";
import { getProviderCapabilities } from "../provider-capabilities";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { OpenAIChatCompletionsRequest } from "../types/api";
import { onChatThreadsDeleted } from "../utils/chat-thread-tombstones";
import {
  buildExternalRoutingFields,
  resolveExternalRouting,
} from "../utils/chat-title";
import {
  localCompactionFields,
  localSamplingFields,
} from "../utils/local-request-fields";
import { extractDeltaText } from "../utils/parse-assistant-content";

type MessageLike = { role: string; content: readonly unknown[] };

const SIDE_CHATS_KEY = accountDatabaseName("unsloth_side_chats");

function sideChatStorage(): Storage | null {
  try {
    return globalThis.sessionStorage ?? null;
  } catch {
    return null;
  }
}

// Per chat key (browser store `chat`); kept for the window's session, like the panel's tabs.
const useSideChatStore = create<{
  turns: Record<string, SideTurn[]>;
  running: Record<string, boolean>;
}>(() => ({
  turns: parseSideChats(sideChatStorage()?.getItem(SIDE_CHATS_KEY) ?? null),
  running: {},
}));

useSideChatStore.subscribe((state, previous) => {
  if (state.turns === previous.turns) return;
  try {
    sideChatStorage()?.setItem(SIDE_CHATS_KEY, serializeSideChats(state.turns));
  } catch {
    // A full or blocked storage only loses the side chats on reload.
  }
});

/** A new chat's key changes when it is first saved: its side chat, and an answer still streaming, follow it. */
function moveSideChat(from: string, to: string | null): void {
  const run = runs.get(from);
  runs.delete(from);
  if (run && to) {
    run.chat = to;
    runs.set(to, run);
  } else run?.controller.abort();
  useSideChatStore.setState((state) => {
    const { [from]: moved, ...turns } = state.turns;
    const { [from]: wasRunning, ...running } = state.running;
    if (!moved && !wasRunning) return state;
    const keep = to && !(to in turns);
    return {
      turns: keep && moved ? { ...turns, [to]: moved } : turns,
      running: keep && run ? { ...running, [to]: true } : running,
    };
  });
}

onChatAdopted((from, to) => moveSideChat(from, to));
onChatThreadsDeleted((threadIds) => {
  for (const threadId of threadIds)
    moveSideChat(chatKeyOfThread(threadId), null);
});
type SideRun = { chat: string; controller: AbortController };
// By chat key; `chat` is read at each update, so a moved run keeps writing to its turn.
const runs = new Map<string, SideRun>();
let mainThreadMessages: () => readonly MessageLike[] = () => [];

/** Lets the side chat read the main chat, which lives in the thread's runtime, not the panel's. */
export function MainThreadBridge() {
  const aui = useAui();
  useEffect(() => {
    mainThreadMessages = () =>
      aui.thread().getState().messages as readonly MessageLike[];
    return () => {
      mainThreadMessages = () => [];
    };
  }, [aui]);
  return null;
}

export function useSideChatRunning(chat: string): boolean {
  return useSideChatStore((state) => state.running[chat] === true);
}

async function sideChatRequest(
  messages: ReturnType<typeof sideChatMessages>,
): Promise<OpenAIChatCompletionsRequest | null> {
  const state = useChatRuntimeStore.getState();
  const checkpoint = state.params.checkpoint;
  const routing = resolveExternalRouting(checkpoint);
  if (routing.kind === "unavailable") return null;
  if (routing.kind === "local") {
    return sideChatBody(messages, {
      local: true,
      model: servedCheckpoint(
        state.loadedModels,
        checkpoint,
        state.activeGgufVariant,
      ),
      fields: {
        ...localSamplingFields(state.params),
        // No thread_id: a side question must not touch the main chat's compaction state.
        ...localCompactionFields(state, true),
      },
    });
  }
  const caps = getProviderCapabilities(
    routing.provider.providerType,
    routing.provider.apiType,
    routing.modelId,
    routing.provider.baseUrl,
  );
  return sideChatBody(messages, {
    local: false,
    model: checkpoint,
    fields: {
      // Forwarded verbatim, so only what the provider accepts.
      ...(caps?.temperature !== false
        ? { temperature: state.params.temperature }
        : {}),
      ...(await buildExternalRoutingFields(routing)),
    },
  });
}

export function useSideChatAvailable(): boolean {
  const checkpoint = useChatRuntimeStore((state) => state.params.checkpoint);
  const resident = useChatRuntimeStore((state) => state.residentCheckpoint);
  if (!checkpoint) return false;
  if (isExternalModelId(checkpoint))
    return resolveExternalRouting(checkpoint).kind === "external";
  return resident !== null;
}

function patchTurn(chat: string, id: string, patch: Partial<SideTurn>) {
  useSideChatStore.setState((state) => ({
    turns: {
      ...state.turns,
      [chat]: (state.turns[chat] ?? []).map((turn) =>
        turn.id === id ? { ...turn, ...patch } : turn,
      ),
    },
  }));
}

async function ask(
  chat: string,
  question: string,
  failure: string,
): Promise<void> {
  const earlier = useSideChatStore.getState().turns[chat] ?? [];
  const turn: SideTurn = {
    id: `side-${Date.now().toString(36)}`,
    question,
    answer: "",
  };
  useSideChatStore.setState((state) => ({
    turns: { ...state.turns, [chat]: [...earlier, turn] },
    running: { ...state.running, [chat]: true },
  }));
  const controller = new AbortController();
  const run: SideRun = { chat, controller };
  runs.set(chat, run);
  let answer = "";
  try {
    const body = await sideChatRequest(
      sideChatMessages(
        sideChatHistory(mainThreadMessages()),
        earlier,
        question,
      ),
    );
    if (!body) throw new Error(failure);
    const stream = streamChatCompletions(body, controller.signal);
    for await (const chunk of stream) {
      const delta = extractDeltaText(chunk.choices?.[0]?.delta?.content).text;
      if (delta) {
        answer += delta;
        patchTurn(run.chat, turn.id, { answer: visibleAnswer(answer) });
      }
    }
  } catch (error) {
    if (!controller.signal.aborted) {
      patchTurn(run.chat, turn.id, {
        error:
          error instanceof Error && error.message ? error.message : failure,
      });
    }
  } finally {
    if (runs.get(run.chat) === run) runs.delete(run.chat);
    useSideChatStore.setState((current) => ({
      running: { ...current.running, [run.chat]: false },
    }));
  }
}

function SideTurnView({ turn, running }: { turn: SideTurn; running: boolean }) {
  const t = useT();
  return (
    <div className="flex flex-col gap-2">
      <div
        dir="auto"
        className="ms-8 self-end whitespace-pre-wrap break-words rounded-2xl bg-muted px-3.5 py-2 text-sm"
      >
        {turn.question}
      </div>
      {turn.error ? (
        <p role="alert" className="text-sm text-destructive">
          {turn.error}
        </p>
      ) : (
        <div
          dir="auto"
          className="whitespace-pre-wrap break-words text-sm leading-relaxed"
        >
          {turn.answer ||
            (running ? (
              <span className="text-muted-foreground">
                {t("browser.surfaces.sideThinking")}
              </span>
            ) : null)}
        </div>
      )}
      {turn.answer && !running ? (
        <div>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 px-2 text-xs text-muted-foreground"
            onClick={() =>
              useChatArtifactsStore.getState().stageFixPrompt(turn.answer)
            }
          >
            {t("browser.surfaces.sideBringBack")}
          </Button>
        </div>
      ) : null}
    </div>
  );
}

/** The Side chat tab: questions about the chat that never enter it. */
export function SideChatPanel() {
  const t = useT();
  const chat = useBrowserStore((state) => state.chat);
  const turns = useSideChatStore((state) => state.turns[chat]) ?? [];
  const running = useSideChatStore((state) => state.running[chat] === true);
  const available = useSideChatAvailable();
  const [draft, setDraft] = useState("");
  const list = useRef<HTMLDivElement>(null);
  const lastAnswer = turns.at(-1)?.answer;
  // biome-ignore lint/correctness/useExhaustiveDependencies: follow the newest text as it streams
  useEffect(() => {
    list.current?.scrollTo({ top: list.current.scrollHeight });
  }, [turns.length, lastAnswer]);
  const send = () => {
    const question = draft.trim();
    if (!question || running || !available) return;
    setDraft("");
    void ask(chat, question, t("browser.surfaces.sideFailed"));
  };
  return (
    <div className="flex size-full min-h-0 flex-col">
      <div className="flex items-center gap-2 border-b border-border/70 px-4 py-2.5">
        <HugeiconsIcon
          icon={BubbleChatIcon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <div className="min-w-0 flex-1">
          <h2 className="text-sm font-medium text-foreground">
            {t("browser.surfaces.side")}
          </h2>
          <p className="truncate text-xs text-muted-foreground">
            {t("browser.surfaces.sideNote")}
          </p>
        </div>
        {turns.length > 0 && !running ? (
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={t("browser.surfaces.sideClear")}
            title={t("browser.surfaces.sideClear")}
            onClick={() =>
              useSideChatStore.setState((state) => {
                const { [chat]: _cleared, ...rest } = state.turns;
                return { turns: rest };
              })
            }
          >
            <HugeiconsIcon icon={Delete02Icon} strokeWidth={1.75} />
          </Button>
        ) : null}
      </div>
      <div
        ref={list}
        className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-4 py-4"
      >
        {turns.length === 0 ? (
          <p className="m-auto max-w-72 text-center text-sm text-muted-foreground">
            {t(
              available
                ? "browser.surfaces.sideDescription"
                : "browser.surfaces.sideEmpty",
            )}
          </p>
        ) : (
          turns.map((turn, index) => (
            <SideTurnView
              key={turn.id}
              turn={turn}
              running={running && index === turns.length - 1}
            />
          ))
        )}
      </div>
      <form
        className="flex items-end gap-2 border-t border-border/70 p-3"
        onSubmit={(event) => {
          event.preventDefault();
          send();
        }}
      >
        <textarea
          value={draft}
          rows={2}
          disabled={!available}
          dir="auto"
          aria-label={t("browser.surfaces.sidePlaceholder")}
          placeholder={t("browser.surfaces.sidePlaceholder")}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (
              event.key === "Enter" &&
              !event.shiftKey &&
              !event.nativeEvent.isComposing
            ) {
              event.preventDefault();
              send();
            }
          }}
          className="max-h-40 min-h-10 flex-1 resize-none rounded-xl bg-muted px-3 py-2 text-sm outline-none placeholder:text-muted-foreground disabled:opacity-60"
        />
        {running ? (
          <Button
            type="button"
            size="icon"
            variant="secondary"
            aria-label={t("browser.surfaces.sideStop")}
            onClick={() => runs.get(chat)?.controller.abort()}
          >
            <HugeiconsIcon icon={StopIcon} strokeWidth={1.75} />
          </Button>
        ) : (
          <Button
            type="submit"
            size="icon"
            aria-label={t("browser.surfaces.sideSend")}
            disabled={!available || !draft.trim()}
            className="rounded-full"
          >
            <HugeiconsIcon icon={ArrowUp02Icon} strokeWidth={2} />
          </Button>
        )}
      </form>
    </div>
  );
}
