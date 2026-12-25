// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { characterModelAnswers } from "@/features/characters/answering-model";
import {
  AUDIO_ATTACHMENT_ACCEPT,
  fileToBase64,
  getAudioAddError,
  getAudioLengthError,
  getAudioSizeError,
  maxAudioFilesFor,
} from "@/lib/audio-utils";
import type {
  Attachment,
  AttachmentAdapter,
  CompleteAttachment,
  PendingAttachment,
} from "@assistant-ui/react";
import { translate } from "@/i18n";
import { toast } from "sonner";
import { micClipRecording } from "./adapters/mic-clip-state";
import { attachmentIdFor } from "./voice/voice-clip";
import { externalModelLabel } from "./lib/external-model-label";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { recordingTranscriptTarget } from "./utils/recording-transcript";

// crypto.randomUUID is undefined in non-secure contexts (HTTP over a LAN IP).
export function newAttachmentId(): string {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

const AUDIO_ADD_TOAST_ID = "audio-attachment-limit";

function refuseWithTranscript(reason: string, file: File): never {
  const open = recordingTranscriptTarget();
  toast.error(reason, {
    id: AUDIO_ADD_TOAST_ID,
    ...(open && {
      duration: 15_000,
      action: {
        label: translate("settings.voice.dictation.recordingTranscribe"),
        onClick: () => open(file),
      },
    }),
  });
  throw new Error(reason);
}

// A loaded model without audio rejects at add(); with none loaded, the send path checks it later.
export class AudioAttachmentAdapter implements AttachmentAdapter {
  // MIME is unreliable for m4a, so also match by extension; no .webm/.mp4/.m4v, which would claim video.
  accept = AUDIO_ATTACHMENT_ACCEPT;
  // Pending clip sizes by id; caps cover all clips in a message.
  private readonly attachmentSizes = new Map<string, number>();

  async add({ file }: { file: File }): Promise<PendingAttachment> {
    const state = useChatRuntimeStore.getState();
    const checkpoint = state.params.checkpoint;
    const activeModel = state.models.find((m) => m.id === checkpoint);
    const modelLoaded = !!checkpoint && !state.modelLoading && !characterModelAnswers(state);
    let unavailableReason: string | null = null;
    if (modelLoaded && !activeModel?.hasAudioInput) {
      // Provider models have no `models` row, so parse the id instead of showing external:: raw.
      const label =
        activeModel?.name ||
        externalModelLabel(checkpoint) ||
        checkpoint ||
        "Current model";
      unavailableReason = `${label} cannot accept audio. Load an audio-input model before attaching audio files.`;
    }
    if (unavailableReason) {
      refuseWithTranscript(unavailableReason, file);
    }
    // A staged store clip would be dropped if sent alongside attachments.
    if (state.pendingAudioBase64) {
      const stagedReason =
        "Send or remove the staged audio clip before attaching more audio.";
      toast.error(stagedReason, { id: AUDIO_ADD_TOAST_ID });
      throw new Error(stagedReason);
    }
    if (micClipRecording()) {
      const recordingReason = "Stop the recording before attaching more audio.";
      toast.error(recordingReason, { id: AUDIO_ADD_TOAST_ID });
      throw new Error(recordingReason);
    }
    let totalSize = 0;
    for (const size of this.attachmentSizes.values()) totalSize += size;
    const addReason = getAudioAddError(
      this.attachmentSizes.size,
      totalSize,
      file.size,
      maxAudioFilesFor(modelLoaded ? activeModel : undefined),
    );
    if (addReason && addReason === getAudioSizeError(file.size)) {
      refuseWithTranscript(addReason, file);
    }
    if (addReason) {
      // Shared id so a large batch toasts once.
      toast.error(addReason, { id: AUDIO_ADD_TOAST_ID });
      throw new Error(addReason);
    }

    const id = attachmentIdFor(file, newAttachmentId());
    // Counted before the probe, so clips added together still share one limit.
    this.attachmentSizes.set(id, file.size);
    const lengthReason = await getAudioLengthError(file);
    if (lengthReason) {
      this.attachmentSizes.delete(id);
      refuseWithTranscript(lengthReason, file);
    }
    return {
      id,
      type: "file",
      name: file.name,
      contentType: file.type,
      file,
      status: { type: "requires-action", reason: "composer-send" },
    };
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    try {
      const base64 = await fileToBase64(attachment.file);
      // Backend takes raw base64; format only satisfies the part type.
      const format = attachment.contentType === "audio/mpeg" ? "mp3" : "wav";
      return {
        id: attachment.id,
        type: "file",
        name: attachment.name,
        contentType: attachment.contentType,
        content: [{ type: "audio", audio: { data: base64, format } }],
        status: { type: "complete" },
      };
    } finally {
      this.attachmentSizes.delete(attachment.id);
    }
  }

  remove(attachment: Attachment): Promise<void> {
    this.attachmentSizes.delete(attachment.id);
    return Promise.resolve();
  }
}
