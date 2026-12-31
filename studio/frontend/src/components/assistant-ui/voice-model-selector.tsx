// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Spinner } from "@/components/ui/spinner";
import { usePlatformStore } from "@/config/env";
import { audioModelsForTask } from "@/features/audio/catalog";
import { VoiceList } from "@/features/audio/components/voice-list";
import { npuTtsRows } from "@/features/audio/npu-speech";
import { pageModels } from "@/features/audio/page-models";
import { ClosePopup } from "@/features/audio/simple/popup-list";
import { audioRowMatchesWorkflow } from "@/features/audio/picker-filter";
import { useAudioVoicesStore } from "@/features/audio/stores/audio-voices-store";
import { useChatRuntimeStore } from "@/features/chat";
import {
  isNpuVoice,
  VOICE_TTS_MODELS,
  voiceTtsCanClone,
} from "@/features/chat/voice/voice-models";
import { ModelSelector } from "@/features/model-picker";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import { useNpuStatus } from "@/features/npu";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type FC, useMemo, useState } from "react";

interface VoiceModelSelectorProps {
  value: string;
  ggufVariant?: string;
  onValueChange: (id: string, variant?: string) => void;
  loading?: boolean;
  loaded?: boolean;
  disabled?: boolean;
  className?: string;
}

const VOICE_TTS_RANK = new Map(
  VOICE_TTS_MODELS.map((id, i) => [id.toLowerCase(), i]),
);
const TTS_TASKS = ["text-to-speech", "text-to-audio"] as const;
const speakRow = (row: Parameters<typeof audioRowMatchesWorkflow>[0]) =>
  audioRowMatchesWorkflow(row, "speak");

export const VoiceModelSelector: FC<VoiceModelSelectorProps> = ({
  value,
  ggufVariant,
  onValueChange,
  loading = false,
  loaded = false,
  disabled = false,
  className,
}) => {
  const [open, setOpen] = useState(false);
  const [voiceOpen, setVoiceOpen] = useState(false);
  const navigate = useNavigate();
  const isMac = usePlatformStore((s) => s.deviceType) === "mac";
  const savedVoiceId = useChatRuntimeStore((s) => s.selectedVoiceId);
  const setSavedVoiceId = useChatRuntimeStore((s) => s.setSelectedVoiceId);
  const savedVoices = useAudioVoicesStore((s) => s.voices);
  const canClone = voiceTtsCanClone(value);

  const [npuStatus] = useNpuStatus();
  const npuModels = useMemo(
    () =>
      npuTtsRows(npuStatus?.tts_models, "speak").map(({ id, name }) => ({
        id,
        name,
        description: "Text-to-speech",
      })),
    [npuStatus?.tts_models],
  );
  const ggufModels = useMemo(
    () =>
      pageModels("speak", audioModelsForTask("tts"), { isMac })
        .filter((m) => VOICE_TTS_RANK.has(m.id.toLowerCase()))
        .sort(
          (a, b) =>
            (VOICE_TTS_RANK.get(a.id.toLowerCase()) ?? 0) -
            (VOICE_TTS_RANK.get(b.id.toLowerCase()) ?? 0),
        ),
    [isMac],
  );

  const savedName = savedVoices.find((v) => v.id === savedVoiceId)?.name;

  return (
    <div
      className={cn(
        "flex min-w-0 items-center gap-1",
        disabled && "pointer-events-none opacity-50",
      )}
      aria-disabled={disabled || undefined}
      title={disabled ? "Select a chat model first" : undefined}
    >
      {loading && <Spinner className="size-3.5 shrink-0 text-amber-500" />}
      <ModelSelector
        models={[...npuModels, ...ggufModels]}
        rowFilter={speakRow}
        value={value}
        activeGgufVariant={ggufVariant || undefined}
        loaded={loaded}
        loadedModelIdOverride={loaded ? value : undefined}
        onValueChange={(id, meta) => {
          if (!isNpuVoice(id) && !VOICE_TTS_RANK.has(id.toLowerCase())) {
            toast.info("Voice mode can't speak with that model yet.");
            return;
          }
          onValueChange(id, meta.ggufVariant);
        }}
        variant="ghost"
        className={cn("!h-8.5", className)}
        task={[...TTS_TASKS]}
        catalog={AUDIO_CATALOG}
        placeholder="Select voice"
        open={!disabled && open}
        onOpenChange={(next) => setOpen(!disabled && next)}
      />
      {canClone && (
        <Popover
          open={!disabled && voiceOpen}
          onOpenChange={(next) => setVoiceOpen(!disabled && next)}
        >
          <PopoverTrigger asChild={true}>
            <button
              type="button"
              className={cn(
                "flex h-8.5 min-w-0 items-center gap-1.5 rounded-[10px] px-3 text-sm transition-colors hover:bg-nav-surface-hover",
                className,
              )}
              aria-label="Choose a saved voice"
            >
              <span className="min-w-0 truncate text-ui-14 text-muted-foreground">
                {savedName ?? "Model's own voice"}
              </span>
              <HugeiconsIcon
                icon={ArrowDown01Icon}
                className="size-3.5 shrink-0 text-muted-foreground"
                strokeWidth={2}
              />
            </button>
          </PopoverTrigger>
          <PopoverContent
            align="start"
            sideOffset={6}
            className="unsloth-model-selector-menu menu-soft-surface w-85 gap-0 rounded-lg border-0 p-1.5 ring-0"
          >
            <div className="px-2 pb-1 pt-0.5 text-ui-11 font-semibold uppercase tracking-wide text-muted-foreground">
              Voice
            </div>
            {/* VoiceList's own first row is the model's own voice. */}
            <ClosePopup value={() => setVoiceOpen(false)}>
              <VoiceList
                speaker={{ model: value || null, voiceOption: null, clones: true }}
                ready={[]}
                picked={savedVoiceId || null}
                disabled={disabled}
                onPick={(voice) => setSavedVoiceId(voice?.saved?.id ?? "")}
                onVoicesPage={() => {
                  setVoiceOpen(false);
                  void navigate({ to: "/audio", search: { workflow: "speak" } });
                }}
              />
            </ClosePopup>
          </PopoverContent>
        </Popover>
      )}
    </div>
  );
};
