// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { requestSttDownload } from "@/features/settings/stores/stt-download-prompt-store";
import {
  type DictationEngine,
  sttModelVariant,
  useVoiceSettingsStore,
} from "@/features/settings/stores/voice-settings-store";
import { toast } from "@/lib/toast";
import type { DictationAdapter } from "@assistant-ui/react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useExternalProvidersStore } from "../stores/external-providers-store";
import { maxAudioFilesFor } from "@/lib/audio-utils";
import { composerTargets } from "../utils/composer-targets";
import { micClipRoom, micSendsAudioToModel } from "../utils/mic-target";
import {
  currentDictationEntryMode,
  insecureDictationGuidance,
} from "../utils/dictation-entry";
import {
  StudioModelDictationAdapter,
  fetchSttStatus,
  sttEngineStatusFor,
  sttQuantDownloaded,
} from "./studio-model-dictation-adapter";
import { stopActiveSpeech } from "../voice/active-speech";
import { PcmRecorder } from "./pcm-recorder";
import {
  discardClipWhenModelChanges,
  listenForAudioClip,
} from "./studio-audio-clip-adapter";
import {
  type StudioDictationSession,
  StudioWebSpeechDictationAdapter,
} from "./studio-web-speech-dictation-adapter";
import { getVoiceMode, startVoiceListen } from "../voice/voice-loop-bridge";

// assistant-ui only exposes stop, which transcribes.
let activeSession: StudioDictationSession | null = null;

export function activeStudioDictation(): StudioDictationSession | null {
  return activeSession;
}

function cancelActiveRecording(): void {
  const session = activeSession;
  activeSession = null;
  const phase = session?.progress?.get().phase ?? "recording";
  if (phase === "recording") session?.cancel();
}

type AudioClipTarget = {
  add: (file: File) => Promise<unknown> | unknown;
  attached: () => readonly { name: string; type: string; size: number }[];
};
const audioClipTargets = composerTargets<AudioClipTarget>();
export const setMicAudioClipTarget = audioClipTargets.set;

export function micRecordsForModel(threadId: string): boolean {
  if (!audioClipTargets.get(threadId)) return false;
  const { micTarget } = useVoiceSettingsStore.getState();
  const { params, models, modelLoading } = useChatRuntimeStore.getState();
  const activeModel = modelLoading
    ? undefined
    : models.find((model) => model.id === params.checkpoint);
  return micSendsAudioToModel(micTarget, activeModel?.hasAudioInput === true);
}

function usesRecordedAudio(dictationEngine: DictationEngine): boolean {
  return dictationEngine !== "browser";
}

function customSttConfigured(): boolean {
  const { sttProviderId, sttProviderModel } = useVoiceSettingsStore.getState();
  const { providers } = useExternalProvidersStore.getState();
  const providerId = sttProviderId.trim();
  return Boolean(
    providerId &&
    sttProviderModel.trim() &&
    providers.some((provider) => provider.id === providerId),
  );
}

export class StudioDictationAdapter implements DictationAdapter {
  // undefined follows the active chat; null links no chat (e.g. Compare).
  private readonly chatId: string | null | undefined;
  // Side chats have a recording bar but no navigable chat in Dictation history.
  private readonly historyChatId: string | null | undefined;
  private readonly language: string | undefined;
  private readonly detectLanguage: boolean;
  private readonly getThreadId: (() => string) | undefined;
  private readonly voiceLoop: boolean;

  constructor(
    options: {
      chatId?: string | null;
      unlinkHistory?: boolean;
      language?: string;
      detectLanguage?: boolean;
      getThreadId?: () => string;
      voiceLoop?: boolean;
    } = {},
  ) {
    this.chatId = options.chatId;
    this.historyChatId = options.unlinkHistory ? null : options.chatId;
    this.language = options.language;
    this.detectLanguage = options.detectLanguage === true;
    this.getThreadId = options.getThreadId;
    this.voiceLoop = options.voiceLoop !== false;
  }

  static isSupported(
    dictationEngine: DictationEngine = useVoiceSettingsStore.getState()
      .dictationEngine,
  ): boolean {
    if (dictationEngine === "custom" && !customSttConfigured()) {
      return false;
    }
    return usesRecordedAudio(dictationEngine)
      ? StudioModelDictationAdapter.isSupported()
      : StudioWebSpeechDictationAdapter.isSupported();
  }

  listen(): StudioDictationSession {
    const session = this.createSession();
    cancelActiveRecording();
    stopActiveSpeech();
    activeSession = session;
    const clear = () => {
      if (activeSession === session) {
        activeSession = null;
      }
    };
    session.onSpeechEnd(clear);
    session.onEnd?.(clear);
    const resume = session.resume?.bind(session);
    if (resume) {
      session.resume = () => {
        if (activeSession !== session) cancelActiveRecording();
        stopActiveSpeech();
        activeSession = session;
        resume();
      };
    }
    return session;
  }

  private createSession(): StudioDictationSession {
    // First, whatever the mic target; a null chatId (annotations, Compare) and the side chat keep plain dictation.
    if (this.voiceLoop && this.chatId !== null && getVoiceMode() === "active") {
      const session = startVoiceListen();
      if (session) return session;
    }
    const threadId = this.getThreadId?.() ?? "";
    const clipTarget = audioClipTargets.get(threadId);
    if (clipTarget && micRecordsForModel(threadId)) {
      if (!PcmRecorder.isSupported()) {
        throw new Error("Voice recording is not supported in this browser.");
      }
      const { params, models, modelLoading, pendingAudioBase64 } =
        useChatRuntimeStore.getState();
      const activeModel = modelLoading
        ? undefined
        : models.find((model) => model.id === params.checkpoint);
      const room = micClipRoom(
        clipTarget.attached(),
        maxAudioFilesFor(activeModel),
        !!pendingAudioBase64,
      );
      const session = listenForAudioClip(clipTarget.add, room);
      discardClipWhenModelChanges(session, useChatRuntimeStore);
      return session;
    }
    const { dictationEngine } = useVoiceSettingsStore.getState();
    if (usesRecordedAudio(dictationEngine)) {
      if (dictationEngine === "custom" && !customSttConfigured()) {
        throw new Error(
          "Custom transcription is not configured. Pick a provider and model in Settings → Voice.",
        );
      }
      if (StudioModelDictationAdapter.isSupported()) {
        return new StudioModelDictationAdapter({
          chatId: this.historyChatId,
          hasRecordingBar: this.chatId !== null,
          language: this.language,
          detectLanguage: this.detectLanguage,
        }).listen();
      }
      throw new Error(
        dictationEngine === "custom"
          ? "Voice recording is not supported in this browser."
          : "Local model dictation is not supported in this browser.",
      );
    }
    if (StudioWebSpeechDictationAdapter.isSupported()) {
      return new StudioWebSpeechDictationAdapter({
        chatId: this.historyChatId,
        language: this.language,
      }).listen();
    }
    throw new Error("Browser dictation is not supported in this browser.");
  }
}

export function isStudioDictationAvailable(
  dictationEngine: DictationEngine = useVoiceSettingsStore.getState()
    .dictationEngine,
): boolean {
  return StudioDictationAdapter.isSupported(dictationEngine);
}

export function notifyStudioDictationUnavailable(
  dictationEngine: DictationEngine = useVoiceSettingsStore.getState()
    .dictationEngine,
): void {
  if (typeof window !== "undefined" && !window.isSecureContext) {
    toast.error("Voice typing needs a secure connection.", {
      description: insecureDictationGuidance(currentDictationEntryMode()),
    });
    return;
  }
  if (dictationEngine === "custom" && !customSttConfigured()) {
    toast.error("Custom transcription isn't configured.", {
      description: "Pick a provider and model in Voice settings.",
    });
    return;
  }
  if (usesRecordedAudio(dictationEngine)) {
    toast.error("Voice recording isn't available in this browser.");
    return;
  }
  void offerLocalDictation();
}

async function offerLocalDictation(): Promise<void> {
  const { sttModel, sttGgufVariant, setDictationEngine } =
    useVoiceSettingsStore.getState();
  const ggufVariant = sttModelVariant(sttModel, sttGgufVariant);
  try {
    const status = await fetchSttStatus(undefined, sttModel);
    const engine = sttEngineStatusFor(status, sttModel);
    if (engine && !engine.available) {
      toast.error("Local transcription isn't installed on this server.", {
        description:
          "Run `unsloth studio update` to install it, then choose a model in Voice settings.",
      });
      return;
    }
    if (
      engine?.downloaded_models.includes(sttModel) &&
      (await sttQuantDownloaded(sttModel, ggufVariant))
    ) {
      setDictationEngine("model");
      toast.success("Switched to local transcription.", {
        description:
          "Voice typing isn't available in this browser. Press the mic again to dictate.",
      });
      return;
    }
  } catch {
  }
  requestSttDownload(sttModel, { selectLocalEngine: true, ggufVariant });
}
