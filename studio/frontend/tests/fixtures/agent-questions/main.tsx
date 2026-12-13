// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AssistantRuntimeProvider,
  useLocalRuntime,
  useRemoteThreadListRuntime,
  type ChatModelAdapter,
  type unstable_RemoteThreadListAdapter,
} from "@assistant-ui/react";
import { createRoot } from "react-dom/client";
// eslint-disable-next-line no-restricted-imports -- Exercises the real panel without adding a test-only export to the feature barrel.
import { QuestionsForThread } from "@/features/chat/components/user-questions";
import { setLocale, type Locale } from "@/i18n";
import {
  CONTINUE_RESPONSE_EVENT,
  ResumeConversationControl,
  useChatRuntimeStore,
} from "@/features/chat";
import {
  ComposerModelPickerContext,
  type ComposerModelPickerSource,
} from "@/components/assistant-ui/composer-model-picker/context";
import "./styles.css";

const params = new URLSearchParams(location.search);
await setLocale((params.get("locale") ?? "en") as Locale);
document.documentElement.classList.toggle("dark", params.has("dark"));
document.documentElement.dir = params.has("rtl") ? "rtl" : "ltr";
const adapter: ChatModelAdapter = {
  async *run(options) {
    Object.assign(window, {
      workRun: { messages: options.messages, custom: options.runConfig.custom },
    });
    yield { content: [{ type: "text", text: "Continued reply" }] };
  },
};
Object.assign(window, {
  resumeEvents: [] as string[],
  pickerEvents: [] as boolean[],
  nativeContinuations: [] as string[],
  setResumeModel: (checkpoint: string, speech = false, gguf = true) => {
    const state = useChatRuntimeStore.getState();
    useChatRuntimeStore.setState({
      params: { ...state.params, checkpoint, maxTokens: 100 },
      models: checkpoint
        ? ([
            {
              id: checkpoint,
              name: checkpoint,
              isAudio: speech,
              hasAudioInput: false,
            },
          ] as typeof state.models)
        : [],
      loadedIsGguf: gguf,
      loadedIsMlx: false,
      loadedContextLength: 8192,
      supportsTools: true,
    });
  },
  setAgentRunning: (running: boolean) =>
    useChatRuntimeStore.setState({
      runningByThreadId: running ? { chat: true } : {},
    }),
});
window.addEventListener("unsloth:resume-conversation", (event) => {
  (window as unknown as { resumeEvents: string[] }).resumeEvents.push(
    (event as CustomEvent<string>).detail,
  );
});
window.addEventListener(CONTINUE_RESPONSE_EVENT, (event) => {
  if (!params.has("native")) return;
  const request = (
    event as CustomEvent<{ threadId: string; accept: () => void }>
  ).detail;
  (
    window as unknown as { nativeContinuations: string[] }
  ).nativeContinuations.push(request.threadId);
  request.accept();
});
const metadata = {
  remoteId: "chat",
  status: "regular" as const,
  title: "Fixture",
};
const threads: unstable_RemoteThreadListAdapter = {
  async list() {
    return { threads: [metadata] };
  },
  async fetch() {
    return metadata;
  },
  async initialize() {
    return { remoteId: "chat", externalId: undefined };
  },
  async rename() {},
  async archive() {},
  async unarchive() {},
  async delete() {},
  async generateTitle() {
    throw new Error("Not used by this fixture");
  },
};
function useFixtureRuntime() {
  return useLocalRuntime(adapter, {
    initialMessages: [
      { role: "user", content: [{ type: "text", text: "Original request" }] },
      { role: "assistant", content: [{ type: "text", text: "Partial reply" }] },
    ],
  });
}
export function Harness() {
  const runtime = useRemoteThreadListRuntime({
    runtimeHook: useFixtureRuntime,
    adapter: threads,
    threadId: "chat",
  });
  const picker = {
    open: false,
    onOpenChange: (open: boolean) => {
      (window as unknown as { pickerEvents: boolean[] }).pickerEvents.push(
        open,
      );
    },
  } as ComposerModelPickerSource;
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ComposerModelPickerContext.Provider value={picker}>
        <main className="mx-auto max-w-2xl p-4">
          {params.has("resume") ? (
            <ResumeConversationControl
              disabled={params.has("disabled")}
              visible={!params.has("hidden")}
            />
          ) : (
            <QuestionsForThread threadId={params.get("thread") ?? "chat"} />
          )}
        </main>
      </ComposerModelPickerContext.Provider>
    </AssistantRuntimeProvider>
  );
}
createRoot(document.getElementById("root")!).render(<Harness />);
