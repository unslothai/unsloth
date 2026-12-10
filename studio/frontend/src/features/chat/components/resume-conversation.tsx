// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { useComposerModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { QueueResumeIcon } from "@/components/assistant-ui/queue-resume-icon";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { requestThreadCompaction } from "../stores/compact-request-store";
import {
  CONTINUE_RESPONSE_EVENT,
  WORK_RESUME_KEY,
  resumeNeedsCompaction,
  resumePrompt,
  resumeAllowsModel,
  resumeSupportsCompaction,
} from "../utils/resume-conversation";
import { useChatActive } from "../runtime-provider";
import { toast } from "@/lib/toast";
import { authFetch } from "@/features/auth";
import { isNpuModelId } from "@/features/npu";
import { resumesThought } from "@/features/model-picker";
import {
  parseExternalModelId,
  loadExternalProviders,
} from "../external-providers";
import { resolveModelCatalogEntry } from "../model-catalog";

export const RESUME_CHAT_EVENT = "unsloth:resume-conversation";

/** Prefer the same continuation action as the message menu; never append a visible user prompt. */
export function ResumeConversationControl({
  disabled = false,
  visible = true,
}: { disabled?: boolean; visible?: boolean }) {
  const aui = useAui();
  const active = useChatActive();
  const picker = useComposerModelPickerSource();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const localRunning = useAuiState(({ thread }) => thread.isRunning);
  const serverRunning = useChatRuntimeStore((s) =>
    Boolean(threadId && s.runningByThreadId[threadId]),
  );
  const running = localRunning || serverRunning;
  const lastId = useAuiState(({ thread }) => thread.messages.at(-1)?.id);
  const model = useChatRuntimeStore((s) => s.params.checkpoint);
  const loading = useChatRuntimeStore((s) => s.modelLoading);
  const audioOutputModel = useChatRuntimeStore((s) => !resumeAllowsModel(
    s.models.find((m) => m.id === s.params.checkpoint),
  ));
  const canCompact = useChatRuntimeStore((s) => resumeSupportsCompaction({
    external: Boolean(parseExternalModelId(s.params.checkpoint)),
    supportsTools: s.supportsTools,
    resumableBackend: resumesThought({
      loadedIsGguf: s.loadedIsGguf,
      loadedIsMlx: s.loadedIsMlx,
      activeGgufVariant: s.activeGgufVariant,
      activeNativePathToken: s.activeNativePathToken,
      checkpoint: s.params.checkpoint,
    }),
    npu: isNpuModelId(s.params.checkpoint),
  }));
  const pending = useRef<{
    threadId: string;
    lastId: string | undefined;
  } | null>(null);
  const [checking, setChecking] = useState(false);
  const [capacity, setCapacity] = useState(false);
  const [estimated, setEstimated] = useState(false);
  const inFlight = useRef(false);
  const contextTarget = useRef<{
    threadId: string;
    lastId: string | undefined;
    model: string;
  } | null>(null);

  const append = () => {
    if (
      !threadId ||
      aui.thread().getState().isRunning ||
      useChatRuntimeStore.getState().runningByThreadId[threadId]
    )
      return;
    pending.current = null;
    // Recheck the live model after the asynchronous capacity check or model picker.
    const live = useChatRuntimeStore.getState();
    if (!resumeAllowsModel(live.models.find((m) => m.id === live.params.checkpoint))) {
      toast.info("Choose a chat model to resume this conversation.");
      return;
    }
    let continued = false;
    window.dispatchEvent(
      new CustomEvent(CONTINUE_RESPONSE_EVENT, {
        detail: {
          threadId,
          accept: () => {
            continued = true;
          },
        },
      }),
    );
    if (!continued) {
      const last = aui.thread().getState().messages.at(-1);
      aui
        .thread()
        .startRun({
          parentId: last?.id ?? null,
          runConfig: { custom: { [WORK_RESUME_KEY]: true } },
        });
    }
  };
  const resume = async () => {
    if (!active || !threadId || running || inFlight.current) return;
    if (loading) {
      pending.current = { threadId, lastId };
      return;
    }
    if (!model) {
      pending.current = { threadId, lastId };
      picker?.onOpenChange(true);
      return;
    }
    if (audioOutputModel) {
      pending.current = null;
      toast.info("Choose a chat model to resume this conversation.");
      picker?.onOpenChange(true);
      return;
    }
    const target = { threadId, lastId, model };
    contextTarget.current = target;
    inFlight.current = true;
    setChecking(true);
    try {
      const {
        buildLocalTokenCountHistory,
        buildLocalTokenCountExtras,
        buildLocalTokenCountReasoning,
      } = await import("../api/chat-adapter");
      const { countChatInputTokens } = await import("../api/chat-api");
      const state = aui.thread().getState();
      const history = await buildLocalTokenCountHistory(
        [
          ...state.messages,
          {
            ...resumePrompt(),
            id: "resume-context-preview",
            createdAt: new Date(),
            attachments: [],
          },
        ],
        threadId,
      );
      const extras = await buildLocalTokenCountExtras(threadId, state.messages);
      // The work-resume request can replay previously received answers as well.
      const questionResponse = await authFetch(
        `/api/inference/questions?${new URLSearchParams({ thread_id: threadId, recover: "true" })}`,
      );
      if (!questionResponse.ok)
        throw new Error("Could not check pending question answers. Try again.");
      const questionData = (await questionResponse.json()) as {
        context: typeof history.messages;
      };
      const messages = [...history.messages, ...(questionData.context ?? [])];
      const external = parseExternalModelId(model);
      const provider = external
        ? loadExternalProviders().find((p) => p.id === external.providerId)
        : undefined;
      const runtime = useChatRuntimeStore.getState();
      let window = external
        ? (runtime.externalContextWindows[model]?.window ??
          resolveModelCatalogEntry(provider?.providerType, external.modelId)
            ?.contextLength ??
          0)
        : (runtime.loadedContextLength ?? 0);
      // Images, NPU models and external providers do not support this exact local count endpoint.
      let input =
        Math.ceil(
          JSON.stringify(messages, (key, value) =>
            ["url", "image", "image_b64", "data", "audio_base64"].includes(key)
              ? undefined
              : value,
          ).length / 3,
        ) + 1024;
      let isEstimate = true;
      let countedModel: string | undefined;
      if (!external) {
        try {
          const count = await countChatInputTokens({
            ...extras,
            ...history,
            ...buildLocalTokenCountReasoning(),
            model,
            messages,
          });
          countedModel = count.model;
          input = count.input_tokens;
          window = count.context_length ?? window;
          isEstimate = false;
        } catch {
          // The backend still enforces its actual context limit when generation starts.
        }
      }
      if (countedModel != null && countedModel !== model)
        throw new Error("The loaded model changed. Try Resume again.");
      const live = useChatRuntimeStore.getState();
      if (
        live.params.checkpoint !== model ||
        live.modelLoading ||
        aui.thread().getState().messages.at(-1)?.id !== lastId ||
        contextTarget.current !== target
      )
        return;
      setEstimated(isEstimate);
      if (resumeNeedsCompaction(input, window, live.params.maxTokens)) {
        setCapacity(true);
      } else append();
    } catch (error) {
      toast.error("Could not check conversation context", {
        description:
          error instanceof Error
            ? error.message
            : "Try again or choose another model.",
      });
    } finally {
      inFlight.current = false;
      setChecking(false);
    }
  };
  const resumeRef = useRef(resume);
  useLayoutEffect(() => {
    resumeRef.current = resume;
  });
  useEffect(() => {
    const requested = pending.current;
    if (
      requested &&
      (requested.threadId !== threadId || requested.lastId !== lastId)
    )
      pending.current = null;
    if (requested && pending.current && model && !loading && !running) {
      pending.current = null;
      void resumeRef.current();
    }
  }, [model, loading, running, threadId, lastId]);
  useEffect(() => {
    if (picker && !picker.open && !loading && !model) pending.current = null;
  }, [picker, loading, model]);
  useEffect(() => {
    const handler = (event: Event) => {
      if ((event as CustomEvent<string>).detail === threadId)
        void resumeRef.current();
    };
    window.addEventListener(RESUME_CHAT_EVENT, handler);
    return () => window.removeEventListener(RESUME_CHAT_EVENT, handler);
  }, [threadId]);
  useEffect(
    () => () => {
      contextTarget.current = null;
    },
    [threadId],
  );
  return (
    <>
      {visible && (
        <Button
          type="button"
          variant="primary"
          size="icon"
          className="aui-composer-resume ml-1.5 size-9 rounded-full"
          disabled={disabled || checking || running || Boolean(loading)}
          aria-label={checking ? "Checking context" : "Resume response"}
          title={
            model ? "Resume with the current model" : "Choose a model to resume"
          }
          onClick={() => void resume()}
        >
          <QueueResumeIcon className="size-4" />
        </Button>
      )}
      <Dialog open={capacity} onOpenChange={setCapacity}>
        <DialogContent>
          <DialogTitle>
            {estimated
              ? "This conversation may need more context space"
              : "This conversation needs more context space"}
          </DialogTitle>
          <DialogDescription>
            {canCompact
              ? "Compact the conversation before continuing, or choose a model with a larger context window."
              : "Choose a model with a larger context window. Compaction is not supported by the current model and backend."}
            {" "}Your question answers will remain available.
          </DialogDescription>
          <div className="flex justify-end gap-2">
            <Button
              type="button"
              variant="outline"
              onClick={() => {
                setCapacity(false);
                pending.current = threadId ? { threadId, lastId } : null;
                picker?.onOpenChange(true);
              }}
            >
              Choose model
            </Button>
            {canCompact && <Button
              type="button"
              onClick={() => {
                const target = contextTarget.current;
                setCapacity(false);
                if (
                  !canCompact ||
                  !threadId ||
                  target?.threadId !== threadId ||
                  target.lastId !== lastId ||
                  target.model !== model ||
                  running
                )
                  return;
                requestThreadCompaction(threadId);
                append();
              }}
            >
              Compact and resume
            </Button>}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
