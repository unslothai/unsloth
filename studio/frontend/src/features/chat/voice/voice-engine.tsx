// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { resetPromptQueuesForThread } from "@/components/assistant-ui/thread";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import {
  ORB_IDLE_GRADIENT,
  orbConfig,
  VoiceOrb,
} from "@/components/assistant-ui/voice-orb";
import {
  StudioVoiceLoopAdapter,
  clearHeldTurn,
  voiceWroteBox,
  voiceSubmitPending,
  voiceTextReleaser,
  voiceUtterancePending,
  withoutVoiceText,
} from "@/features/chat/adapters/studio-voice-loop-adapter";
import { useChatProjectScope } from "@/features/chat/chat-project-scope";
import { useTtsPlayer } from "@/features/chat/hooks/use-tts-player";
import { useChatActive } from "@/features/chat/runtime-provider";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { claimThreadCreation } from "@/features/chat/utils/chat-thread-creation-claim";
import { armDictationWhenFree } from "@/features/chat/voice/arm-dictation";
import { latestReplySettled, latestReplyText, replyAfter } from "@/features/chat/voice/latest-reply";
import { deriveOrbState } from "@/features/chat/voice/orb-state";
import {
  getContinuedText,
  getVoiceMode,
  registerVoiceBargeAbort,
  registerVoiceBargeIn,
  registerVoiceListen,
  registerVoicePlayback,
  registerVoiceResume,
  registerVoiceSubmit,
  registerVoiceThreadReset,
  registerVoiceToggle,
  registerVoiceTypedSend,
  setLoopMode,
} from "@/features/chat/voice/voice-loop-bridge";
import { cn } from "@/lib/utils";
import { useAui } from "@assistant-ui/react";
import { MessageSquareIcon } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type FC } from "react";

// Module scope: the first send remounts this component mid-run, and the run's end must still be seen.
let prevRunningAcrossMounts = false;

const PLAYBACK_TAIL_MS = 500;
const VOICE_APPEND_WAIT_MAX_MS = 120_000;
const VOICE_COALESCE_MS = 650;
const VOICE_COALESCE_MAX_RETRIES = 15;
const VOICE_HEARING_HOLD_MAX_MS = 30000;
const SYNTH_GAP_MS = 350;
const REPLY_SETTLE_POLL_MS = 50;
const REPLY_SETTLE_MAX_MS = 2000;

export { VoiceOrb };
export { SttModelSelector } from "@/components/assistant-ui/stt-model-selector";
export { VoiceModelSelector } from "@/components/assistant-ui/voice-model-selector";
export { VadModelSelector } from "@/components/assistant-ui/vad-model-selector";
export { loadVoice, unloadVoice, voiceServing } from "@/features/chat/voice/voice-slot";

registerVoiceListen(() =>
  StudioVoiceLoopAdapter.isSupported() ? new StudioVoiceLoopAdapter().listen() : null,
);

export const VoiceEngine: FC = () => {
  const aui = useAui();
  const [voiceMode, setVoiceModeState] = useState(getVoiceMode());
  const voiceCoalesceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const voiceModeRef = useRef(getVoiceMode());
  const isSpeakingRef = useRef(false);
  const isPlayingRef = useRef(false);
  const playedAtRef = useRef(-Infinity);
  const synthGapTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const auiRef = useRef(aui);
  auiRef.current = aui;
  const projectScope = useChatProjectScope();
  const projectScopeRef = useRef(projectScope);
  projectScopeRef.current = projectScope;

  // The store, not useAuiState: it survives the composer remount on first send.
  const isThreadRunning = useChatRuntimeStore((s) =>
    s.activeThreadId ? Boolean(s.runningByThreadId[s.activeThreadId]) : false,
  );
  const hasChatModel = useChatRuntimeStore((s) => Boolean(s.params.checkpoint));
  const hasChatModelRef = useRef(hasChatModel);
  hasChatModelRef.current = hasChatModel;
  const rearmSeqRef = useRef(0);
  const resumeListen = useCallback(() => {
    if (useChatRuntimeStore.getState().voiceSlotLoading) return;
    const RETRY_MS = 50;
    const MAX_RUN_WAITS = 64;

    const clickDictate = () => {
      const fresh = auiRef.current.composer();
      // Already listening: startDictation() on a live session tears the mic down.
      if (fresh.getState().dictation) return;
      // Leftover transcript doubles up as the next session appends; a typed draft is the user's.
      const typed = withoutVoiceText(fresh.getState().text);
      if (typed !== null) fresh.setText(typed);
      fresh.startDictation();
    };

    const seq = ++rearmSeqRef.current;

    const wanted = () =>
      voiceModeRef.current === "active" &&
      hasChatModelRef.current &&
      !voiceSubmitPending() &&
      rearmSeqRef.current === seq;

    const attempt = (waits = 0) => {
      if (!wanted()) return;
      if (auiRef.current.thread().getState().isRunning && !isSpeakingRef.current) {
        // The run's end re-arms on its own: back off to 1 s and give up after about a minute.
        if (waits < MAX_RUN_WAITS) {
          setTimeout(() => attempt(waits + 1), Math.min(1000, RETRY_MS << Math.min(waits, 5)));
        }
        return;
      }
      armDictationWhenFree({
        busy: () => Boolean(auiRef.current.composer().getState().dictation),
        wanted,
        start: clickDictate,
        subscribe: (listener) => auiRef.current.subscribe(listener),
      });
    };

    attempt();
  }, []);

  const {
    isSpeaking,
    isPlaying,
    speak,
    beginStream,
    continueStream,
    feedText,
    endStream,
    stop,
    primeAudio,
    pausePlayback,
    resumePlayback,
  } = useTtsPlayer(resumeListen);
  isSpeakingRef.current = isSpeaking;
  if (isPlayingRef.current && !isPlaying) playedAtRef.current = performance.now();
  isPlayingRef.current = isPlaying;
  useEffect(() => {
    // Audible output only (plus echo tail and gaps): before playback an interjection is not held to the barge-in bar.
    registerVoicePlayback(
      () => isPlayingRef.current || performance.now() - playedAtRef.current < PLAYBACK_TAIL_MS,
    );
    return () => registerVoicePlayback(null);
  }, []);
  const beginStreamRef = useRef(beginStream);
  beginStreamRef.current = beginStream;
  const continueStreamRef = useRef(continueStream);
  continueStreamRef.current = continueStream;
  // Read out by an earlier stream: this one speaks only what the reply adds to it.
  const spokenBeforeRef = useRef("");
  const feedTextRef = useRef(feedText);
  feedTextRef.current = feedText;
  const endStreamRef = useRef(endStream);
  endStreamRef.current = endStream;
  const speakRef = useRef(speak);
  speakRef.current = speak;
  const streamBegunRef = useRef(false);
  const [streamSeq, setStreamSeq] = useState(0);
  const streamPollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const replySettleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cancelReplySettle = useCallback(() => {
    if (replySettleTimerRef.current) clearTimeout(replySettleTimerRef.current);
    replySettleTimerRef.current = null;
  }, []);

  const latestAssistantIsReasoning = useCallback((): boolean => {
    const messages = auiRef.current.thread().getState().messages;
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i];
      if (msg.role !== "assistant") continue;
      let reasoning = false;
      for (const part of msg.content as Array<{ type: string; text?: string }>) {
        if (part.type === "text" && part.text) return false;
        if (part.type === "reasoning") reasoning = true;
      }
      return reasoning;
    }
    return false;
  }, []);
  const [isReasoning, setIsReasoning] = useState(false);

  const latestAssistantText = useCallback(
    (): string => latestReplyText(auiRef.current.thread().getState().messages),
    [],
  );

  const submitTranscript = useCallback(() => {
    if (voiceModeRef.current !== "active") return;
    const composer = auiRef.current.composer();
    if (composer.getState().dictation) composer.stopDictation();
    // The chat model went away while this was heard: keep it as a draft, never auto-load a model to send it.
    if (!hasChatModelRef.current) return;
    const text = composer.getState().text.trim();
    if (!text) {
      // No speech is not a barge-in: cutting the reply here truncated it after the first word.
      resumeListen();
      return;
    }
    if (isSpeakingRef.current || isPlayingRef.current) stop();
    const thread = auiRef.current.thread();
    if (thread.getState().isRunning) {
      try {
        thread.cancelRun();
      } catch {
      }
    }
    const activeThreadId = useChatRuntimeStore.getState().activeThreadId;
    if (activeThreadId) resetPromptQueuesForThread(activeThreadId);
    const DEFERRED_CLEAR_MS = 50;
    const releaseVoiceText = voiceTextReleaser();
    const deferredClear = (n: number) => {
      if (voiceModeRef.current !== "active") return;
      const fresh = auiRef.current.composer();
      if (voiceWroteBox(fresh.getState().text)) {
        fresh.setText("");
        if (n < 5) {
          setTimeout(() => deferredClear(n + 1), DEFERRED_CLEAR_MS);
          return;
        }
      }
      releaseVoiceText();
    };

    // First message: the append + startRun path goes stale across the first-send remount.
    if (thread.getState().messages.length === 0) {
      // Stamp before send() awaits attachments; see utils/chat-thread-creation-claim.ts.
      const item = auiRef.current.threadListItem().getState();
      const chat = useChatRuntimeStore.getState();
      claimThreadCreation([item.id, item.remoteId], {
        projectId: projectScopeRef.current,
        incognito: chat.incognito,
        modelId: chat.params.checkpoint ?? "",
        modelGgufVariant: chat.activeGgufVariant,
        createdAt: Date.now(),
      });
      composer.send();
      composer.setText("");
      setTimeout(() => deferredClear(1), DEFERRED_CLEAR_MS);
      return;
    }

    const before = thread.getState().messages.length;
    let appended = false;
    if (composer.getState().attachments.length > 0) {
      // The composer's send carries its attachments; it lands asynchronously, so the window waits for it.
      composer.setText(text);
      composer.send({ startRun: false });
      appended = true;
    } else {
      try {
        auiRef.current.thread().append({
          role: "user",
          content: [{ type: "text", text }],
          createdAt: new Date(),
          startRun: false,
        } as never);
        appended = true;
      } catch {
      }
    }

    if (!appended) {
      composer.send();
      composer.setText("");
      setTimeout(() => deferredClear(1), DEFERRED_CLEAR_MS);
      return;
    }

    composer.setText("");
    setTimeout(() => deferredClear(1), DEFERRED_CLEAR_MS);
    resumeListen();
    const armedAt = Date.now();
    const fireCoalescedRun = (attempt: number) => {
      voiceCoalesceTimerRef.current = null;
      if (voiceModeRef.current !== "active") return;
      // A phrase begun inside the window joins this turn: starting the run now would stop its recorder mid-word.
      const rt = useChatRuntimeStore.getState();
      if ((rt.voiceHearing || rt.voiceTranscribing || voiceUtterancePending()) && Date.now() - armedAt < VOICE_HEARING_HOLD_MAX_MS) {
        voiceCoalesceTimerRef.current = setTimeout(() => fireCoalescedRun(attempt), VOICE_COALESCE_MS);
        return;
      }
      const t = auiRef.current.thread();
      if (t.getState().isRunning) {
        // cancelRun() has not settled yet: retry rather than leave the bubbles unanswered.
        if (attempt < VOICE_COALESCE_MAX_RETRIES) {
          voiceCoalesceTimerRef.current = setTimeout(
            () => fireCoalescedRun(attempt + 1),
            VOICE_COALESCE_MS,
          );
        }
        return;
      }
      const msgs = t.getState().messages;
      // An attachment's send uploads its original first: wait for the message on the clock, not a tick budget.
      if (msgs.length <= before && Date.now() - armedAt < VOICE_APPEND_WAIT_MAX_MS) {
        voiceCoalesceTimerRef.current = setTimeout(() => fireCoalescedRun(attempt + 1), VOICE_COALESCE_MS);
        return;
      }
      const last = msgs.length > 0 ? msgs[msgs.length - 1] : null;
      if (!last || last.role !== "user") return;
      try {
        t.startRun({ parentId: last.id });
      } catch {
      }
    };
    if (voiceCoalesceTimerRef.current) clearTimeout(voiceCoalesceTimerRef.current);
    voiceCoalesceTimerRef.current = setTimeout(
      () => fireCoalescedRun(0),
      VOICE_COALESCE_MS,
    );
  }, [resumeListen, stop]);

  const setVoiceOrbState = useChatRuntimeStore((s) => s.setVoiceOrbState);
  const voiceSlotLoading = useChatRuntimeStore((s) => s.voiceSlotLoading);
  const voiceTranscribing = useChatRuntimeStore((s) => s.voiceTranscribing);
  const voiceHearing = useChatRuntimeStore((s) => s.voiceHearing);
  useEffect(() => {
    const clearSynthGap = () => {
      if (synthGapTimerRef.current) {
        clearTimeout(synthGapTimerRef.current);
        synthGapTimerRef.current = null;
      }
    };
    const decision = deriveOrbState({
      voiceMode,
      hasChatModel,
      voiceSlotLoading,
      voiceHearing,
      isPlaying,
      voiceTranscribing,
      isThreadRunning,
      isReasoning,
      isSpeaking,
    });
    if (decision.kind === "set") {
      clearSynthGap();
      setVoiceOrbState(decision.state);
      return;
    }
    if (synthGapTimerRef.current) return;
    synthGapTimerRef.current = setTimeout(() => {
      synthGapTimerRef.current = null;
      if (
        voiceModeRef.current === "active" &&
        isSpeakingRef.current &&
        !isPlayingRef.current
      ) {
        setVoiceOrbState("synthesizing");
      }
    }, SYNTH_GAP_MS);
  }, [voiceMode, hasChatModel, voiceSlotLoading, voiceHearing, voiceTranscribing, isThreadRunning, isReasoning, isSpeaking, isPlaying, setVoiceOrbState]);

  const wasSlotLoadingRef = useRef(voiceSlotLoading);
  useEffect(() => {
    const was = wasSlotLoadingRef.current;
    wasSlotLoadingRef.current = voiceSlotLoading;
    if (!was || voiceSlotLoading) return;
    if (voiceModeRef.current !== "active" || !hasChatModelRef.current) return;
    resumeListen();
  }, [voiceSlotLoading, resumeListen]);

  useEffect(() => () => {
    if (synthGapTimerRef.current) clearTimeout(synthGapTimerRef.current);
  }, []);

  const activateLoop = useCallback(() => {
    setLoopMode("active");
    voiceModeRef.current = "active";
    setVoiceModeState("active");
    const thread = auiRef.current.thread();
    if (thread.getState().speech) {
      try {
        thread.stopSpeaking();
      } catch {
      }
    }
    if (!hasChatModelRef.current) return;
    if (useChatRuntimeStore.getState().voiceSlotLoading) return;
    if (!auiRef.current.thread().getState().isRunning && !isSpeakingRef.current) {
      auiRef.current.composer().startDictation();
    }
  }, []);

  const armedForModelRef = useRef(hasChatModel);
  useEffect(() => {
    if (armedForModelRef.current === hasChatModel) return;
    armedForModelRef.current = hasChatModel;
    if (!hasChatModel) {
      const composer = auiRef.current.composer();
      if (composer.getState().dictation) composer.stopDictation();
      return;
    }
    if (voiceModeRef.current !== "active") return;
    resumeListen();
  }, [hasChatModel, resumeListen]);

  // Deferred a tick: a New Chat's voice reset runs in the same commit, after this effect.
  useEffect(() => {
    if (getVoiceMode() !== "active" || isThreadRunning) return;
    const id = setTimeout(() => {
      if (getVoiceMode() !== "active") return;
      if (!hasChatModelRef.current) return;
      if (useChatRuntimeStore.getState().voiceSlotLoading) return;
      if (auiRef.current.thread().getState().isRunning || isSpeakingRef.current) return;
      auiRef.current.composer().startDictation();
    }, 0);
    return () => clearTimeout(id);
  }, []);

  const storeVoiceMode = useChatRuntimeStore((s) => s.voiceMode);
  useEffect(() => {
    if (
      storeVoiceMode === "active" &&
      voiceModeRef.current === "configuring"
    ) {
      activateLoop();
    }
  }, [storeVoiceMode, activateLoop]);

  useEffect(() => {
    if (isThreadRunning) {
      cancelReplySettle();
      prevRunningAcrossMounts = true;
      if (voiceModeRef.current === "active") {
        const composer = auiRef.current.composer();
        if (composer.getState().dictation) composer.stopDictation();
        const continued = getContinuedText(useChatRuntimeStore.getState().activeThreadId);
        if (continued) {
          // The run may start before the last one's tail was handed over.
          endStreamRef.current(replyAfter(continued, spokenBeforeRef.current));
          continueStreamRef.current();
        } else {
          beginStreamRef.current();
        }
        spokenBeforeRef.current = continued;
        streamBegunRef.current = true;
        // isSpeaking may already be true (a typed follow-up over a reply): the mic re-arms per stream, not per flip.
        setStreamSeq((n) => n + 1);
        if (streamPollRef.current) clearInterval(streamPollRef.current);
        streamPollRef.current = setInterval(() => {
          feedTextRef.current(replyAfter(latestAssistantText(), spokenBeforeRef.current));
          setIsReasoning(latestAssistantIsReasoning());
        }, 150);
      }
      return;
    }
    if (!prevRunningAcrossMounts) return;
    setIsReasoning(false);
    const streamBegun = streamBegunRef.current;
    streamBegunRef.current = false;

    if (streamPollRef.current) {
      clearInterval(streamPollRef.current);
      streamPollRef.current = null;
    }
    const deadline = Date.now() + REPLY_SETTLE_MAX_MS;
    const closeReply = () => {
      replySettleTimerRef.current = null;
      const settled = latestReplySettled(auiRef.current.thread().getState().messages);
      if (voiceModeRef.current === "active" && !settled && Date.now() < deadline) {
        replySettleTimerRef.current = setTimeout(closeReply, REPLY_SETTLE_POLL_MS);
        return;
      }
      prevRunningAcrossMounts = false;
      if (voiceModeRef.current !== "active") return;
      // No isSpeaking guard: beginStream supersedes, and skipping would dead-end the loop.
      const text = latestAssistantText();
      if (!text) {
        // A run with no answer text still closes its stream, or listening never resumes.
        if (streamBegun) endStreamRef.current("");
        else resumeListen();
        return;
      }
      if (streamBegun) {
        endStreamRef.current(replyAfter(text, spokenBeforeRef.current));
      } else {
        speakRef.current(text);
      }
    };
    closeReply();
  }, [isThreadRunning, resumeListen, latestAssistantText, cancelReplySettle]);

  useEffect(() => {
    if (!isSpeaking) return;
    // The last session may still be in STT when the reply starts: arm when it ends, or barge-in is off for this reply.
    return armDictationWhenFree({
      busy: () => Boolean(auiRef.current.composer().getState().dictation),
      wanted: () => voiceModeRef.current === "active" && !voiceSubmitPending(),
      start: () => auiRef.current.composer().startDictation(),
      subscribe: (listener) => auiRef.current.subscribe(listener),
    });
  }, [isSpeaking, streamSeq]);

  const toggle = useCallback(() => {
    const next: "off" | "configuring" =
      voiceModeRef.current === "off" ? "configuring" : "off";
    setLoopMode(next);
    voiceModeRef.current = next;
    setVoiceModeState(next);
    useChatRuntimeStore.getState().setVoiceMode(next);

    if (next === "configuring") {
      primeAudio();
    }

    if (next === "off") {
      if (voiceCoalesceTimerRef.current) {
        clearTimeout(voiceCoalesceTimerRef.current);
        voiceCoalesceTimerRef.current = null;
      }
      if (streamPollRef.current) {
        clearInterval(streamPollRef.current);
        streamPollRef.current = null;
      }
      // stop() drops the player's stream; a run ending after re-activation must speak, not close a dead stream.
      streamBegunRef.current = false;
      cancelReplySettle();
      clearHeldTurn();
      stop();
      const composer = auiRef.current.composer();
      if (composer.getState().dictation) composer.stopDictation();
    }
  }, [stop, primeAudio, cancelReplySettle]);

  // Chat stays mounted (inert) on other routes: leaving it ends voice so speech can't auto-send there.
  const chatActive = useChatActive();
  useEffect(() => {
    if (!chatActive && voiceModeRef.current !== "off") toggle();
  }, [chatActive, toggle]);

  const threadReset = useCallback(() => {
    if (voiceModeRef.current === "off") return;
    if (voiceCoalesceTimerRef.current) {
      clearTimeout(voiceCoalesceTimerRef.current);
      voiceCoalesceTimerRef.current = null;
    }
    if (streamPollRef.current) {
      clearInterval(streamPollRef.current);
      streamPollRef.current = null;
    }
    streamBegunRef.current = false;
    cancelReplySettle();
    prevRunningAcrossMounts = false;
    clearHeldTurn();
    stop();
    const composer = auiRef.current.composer();
    if (composer.getState().dictation) composer.stopDictation();
    if (voiceModeRef.current === "active") resumeListen();
  }, [stop, resumeListen, cancelReplySettle]);

  useEffect(() => {
    registerVoiceThreadReset(threadReset);
    return () => {
      registerVoiceThreadReset(null);
    };
  }, [threadReset]);

  useEffect(() => {
    if (voiceMode !== "off") return;
    let n = 0;
    const clear = () => {
      if (voiceModeRef.current !== "off") return;
      const c = auiRef.current.composer();
      if (!c.getState().dictation) return;
      c.stopDictation();
      if (n++ < 8) setTimeout(clear, 60);
    };
    clear();
  }, [voiceMode]);

  useEffect(() => {
    return () => {
      rearmSeqRef.current += 1;
      // A project landing swaps the composer without a thread switch: a held phrase must not submit there.
      clearHeldTurn();
      if (voiceCoalesceTimerRef.current) clearTimeout(voiceCoalesceTimerRef.current);
      if (streamPollRef.current) clearInterval(streamPollRef.current);
      if (replySettleTimerRef.current) clearTimeout(replySettleTimerRef.current);
    };
  }, []);

  useEffect(() => {
    registerVoiceTypedSend(() => {
      if (voiceModeRef.current === "active") clearHeldTurn();
    });
    return () => registerVoiceTypedSend(null);
  }, []);

  useEffect(() => {
    registerVoiceToggle(toggle);
    return () => {
      registerVoiceToggle(null);
    };
  }, [toggle]);

  useEffect(() => {
    registerVoiceResume(resumeListen);
    return () => {
      registerVoiceResume(null);
    };
  }, [resumeListen]);

  useEffect(() => {
    registerVoiceBargeIn(() => {
      if (voiceModeRef.current !== "active") return;
      if (!isSpeakingRef.current && !isPlayingRef.current) return;
      pausePlayback();
    });
    registerVoiceBargeAbort(() => {
      if (voiceModeRef.current !== "active") return;
      resumePlayback();
    });
    return () => {
      registerVoiceBargeIn(null);
      registerVoiceBargeAbort(null);
    };
  }, [pausePlayback, resumePlayback]);

  useEffect(() => {
    registerVoiceSubmit(submitTranscript);
    return () => {
      registerVoiceSubmit(null);
    };
  }, [submitTranscript]);

  return null;
};

export const VoiceControlButton: FC = () => {
  const voiceMode = useChatRuntimeStore((s) => s.voiceMode);
  const orbState = useChatRuntimeStore((s) => s.voiceOrbState);
  const collapsed = useChatRuntimeStore((s) => s.voiceOrbCollapsed);
  const setVoiceMode = useChatRuntimeStore((s) => s.setVoiceMode);
  const setVoiceOrbCollapsed = useChatRuntimeStore((s) => s.setVoiceOrbCollapsed);

  if (voiceMode === "off") return null;

  if (voiceMode === "active" && !collapsed) {
    return (
      <TooltipIconButton
        tooltip="Back to chat"
        aria-label="Back to chat"
        type="button"
        variant="ghost"
        className="size-8 rounded-full text-foreground"
        onClick={() => setVoiceOrbCollapsed(true)}
      >
        <MessageSquareIcon className="size-5" />
      </TooltipIconButton>
    );
  }

  const active = voiceMode === "active";
  const gradient =
    active && orbState ? orbConfig[orbState].gradient : ORB_IDLE_GRADIENT;
  const tooltip = active ? "Open voice orb" : "Start voice mode";

  return (
    <TooltipIconButton
      tooltip={tooltip}
      aria-label={tooltip}
      type="button"
      variant="ghost"
      className="size-8 rounded-full"
      onClick={() => {
        setVoiceOrbCollapsed(false);
        if (!active) setVoiceMode("active");
      }}
    >
      <span
        aria-hidden
        className={cn(
          "size-4 rounded-full transition-colors",
          active && orbState === "speaking" && "animate-pulse",
        )}
        style={{ background: gradient }}
      />
    </TooltipIconButton>
  );
};
