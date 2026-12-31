// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import { useAudioVoicesStore } from "@/features/audio/stores/audio-voices-store";
import { useIsAccountOwner } from "@/features/auth";
import { useUserProfileStore } from "@/features/profile/stores/user-profile-store";import {
  type SttDownloadStatus,
  StudioModelDictationAdapter,
  StudioSpeechSynthesisAdapter,
  curateSystemVoices,
  fetchSttStatus,
  generateCustomTtsAudio,
  generateStudioTtsAudio,
  keepSttModelAlive,
  servesMediaRequests,
  loadSttModel,
  releaseTtsAudioUrl,
  startSttDownload,
  sttEngineFor,
  sttEngineStatusFor,
  syncKeepModelsLoaded,
  unloadSttModel,
  useChatRuntimeStore,
  useExternalProvidersStore,
  validateSttModel,
  whisperCppFallbackReason,
  type WhisperCppProblem,
} from "@/features/chat";
import {
  type GgufVariantsResponse,
  formatBytes,
  ggufVariantDisplayLabel,
  hfApiToken,
  invalidateGgufVariantsCache,
  listGgufVariants,
  useHfTokenStore,
  useHubModelSearch,
} from "@/features/hub";
import {
  ensureMicrophonePermission,
  readMicrophonePermission,
} from "@/features/microphone";
import { soundStarted } from "@/features/library/audio-playback";
import { useDebouncedValue, useWheelScrollRef } from "@/hooks";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { MenuTickIcon } from "@/lib/tick-icon";
import { MicIcon } from "@/lib/mic-icon";
import { toast } from "@/lib/toast";
import { Volume02Icon } from "@/lib/volume-icons";
import {
  CheckmarkCircle02Icon,
  Search01Icon,
  StopIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { audioModelLabel } from "../../audio/audio-workspace-utils";
import { canProbeLinuxVoice, linuxVoiceAvailable } from "@/features/chat/voice/linux-system-voice";
import {
  type MultiModelMode,
  loadMultiModelMode,
  updateMultiModelMode,
} from "../api/multi-model";
import {
  type AudioApiModel,
  applyStudioVoicePick,
  builtinVoiceFor,
  builtinVoiceTarget,
  loadedSpeechModelId,
  studioVoiceValue,
  watchAudioModels,
} from "../api/openai-model-catalog";
import { audioVoiceLabel } from "../../audio/audio-options";
import { listOpenAIAudioModels } from "../api/openai-models";
import { DictationDictionaryView } from "../components/dictation-dictionary-view";
import { PickerRow, PickerTrigger } from "../components/picker";
import { RecentDictationsView } from "../components/recent-dictations-view";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";
import { VoiceTypingSettingsSection } from "../components/voice-typing-settings-section";
import {
  isTrackingSttDownload,
  trackSttDownload,
} from "../lib/stt-download-mirror";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import {
  AUDIO_CPP_STT_FOLDER_IDS,
  AUDIO_CPP_STT_MODELS,
  MTMD_STT_MODELS,
  RECENT_DICTATION_LIMIT_OPTIONS,
  RECOMMENDED_STT_MODELS,
  STT_KEEP_ALIVE_OPTIONS,
  STT_CONTEXT_LENGTHS,
  type SttModel,
  type TtsEngine,
  getSttModelRepo,
  isCuratedSttModel,
  isSttModelId,
  isSttModelLanguageCompatible,
  sttListedQuantDownloaded,
  normalizeSttContextLength,
  sttModelName,
  sttModelSize,
  sttModelVariant,
  sttPickerModels,
  sttShownVariant,
  type SttDevice,
  useVoiceSettingsStore,
} from "../stores/voice-settings-store";

// Languages shared by browser speech recognition and local STT.
const STT_RUNTIME_NAMES = new Set(["whisper.cpp", "llama.cpp"]);
/** Whisper medium and up: 5 s of speech took large-v3-turbo 25 s on four cores. */
const SLOW_ON_CPU = /(^|whisper-)(medium|large|turbo)/i;

const WHISPER_CPP_NOTICE = {
  pending: "settings.voice.dictation.sttWhisperCppPending",
  not_installed: "settings.voice.dictation.sttWhisperCppMissing",
  incomplete: "settings.voice.dictation.sttWhisperCppIncomplete",
  failed: "settings.voice.dictation.sttWhisperCppFailed",
} as const satisfies Record<WhisperCppProblem, string>;
const DICTATION_LANGUAGES: { value: string; label: string }[] = [
  { value: "auto", label: "" }, // label rendered via i18n
  { value: "romanized", label: "Romanized (Latin letters)" },
  { value: "en-US", label: "English (US)" },
  { value: "en-GB", label: "English (UK)" },
  { value: "zh-CN", label: "中文 (简体)" },
  { value: "ja-JP", label: "日本語" },
  { value: "ko-KR", label: "한국어" },
  { value: "es-ES", label: "Español" },
  { value: "fr-FR", label: "Français" },
  { value: "de-DE", label: "Deutsch" },
  { value: "it-IT", label: "Italiano" },
  { value: "pt-BR", label: "Português (Brasil)" },
  { value: "ru-RU", label: "Русский" },
  { value: "sv-SE", label: "Svenska" },
  { value: "da-DK", label: "Dansk" },
  { value: "fi-FI", label: "Suomi" },
  { value: "nl-NL", label: "Nederlands" },
  { value: "pl-PL", label: "Polski" },
  { value: "cs-CZ", label: "Čeština" },
  { value: "hu-HU", label: "Magyar" },
  { value: "ro-RO", label: "Română" },
  { value: "mk-MK", label: "Македонски" },
  { value: "uk-UA", label: "Українська" },
  { value: "el-GR", label: "Ελληνικά" },
  { value: "tr-TR", label: "Türkçe" },
  { value: "id-ID", label: "Bahasa Indonesia" },
  { value: "ms-MY", label: "Bahasa Melayu" },
  { value: "vi-VN", label: "Tiếng Việt" },
  { value: "th-TH", label: "ไทย" },
  { value: "hi-IN", label: "हिन्दी" },
  { value: "mr-IN", label: "मराठी" },
  { value: "ur-PK", label: "اردو" },
  { value: "az-AZ", label: "Azərbaycan" },
  { value: "km-KH", label: "ខ្មែរ" },
  { value: "uz-UZ", label: "Oʻzbekcha" },
  { value: "ar-SA", label: "العربية" },
  { value: "fa-IR", label: "فارسی" },
  { value: "he-IL", label: "עברית" },
];

// Keep spoken preview content independent of the interface locale. The system
// voice and loaded local model may not support the language used by the UI.
const TTS_PREVIEW_TEXT =
  "Hello from Unsloth! This is a preview of the selected voice.";

/** Source repository shown under a model row. Curated Whisper models download
 * from the Unsloth GGUF repos, mirrored by the backend (stt_ggml_sidecar.py).
 * A package of the shared GGUF repo is already named after its folder, so its
 * row shows the name alone. */
function sttModelSource(model: SttModel): string {
  if (AUDIO_CPP_STT_MODELS.has(model) || isAudioCppFolderId(model)) {
    return sttModelName(model);
  }
  return isCuratedSttModel(model) && !MTMD_STT_MODELS.has(model)
    ? `unslothai/whisper-${model}-GGUF`
    : getSttModelRepo(model);
}

function SttModelPicker({
  value,
  language,
  downloadedModels,
  loadedModels,
  audioCppModels,
  onChange,
}: {
  value: SttModel;
  language: string;
  downloadedModels: ReadonlySet<string>;
  loadedModels: ReadonlySet<string>;
  audioCppModels: readonly string[];
  onChange: (model: SttModel) => void;
}) {
  const t = useT();
  const hfToken = useHfTokenStore((state) => state.token);
  const [open, setOpen] = useState(false);
  const [folderSizes, setFolderSizes] = useState<ReadonlyMap<string, string>>(
    () => new Map(),
  );
  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    for (const id of AUDIO_CPP_STT_FOLDER_IDS) {
      if (!isSttModelLanguageCompatible(id, language)) continue;
      listGgufVariants(id, hfApiToken(hfToken))
        .then((listing) => {
          const variant =
            listing.variants.find(
              (row) => row.quant === listing.default_variant,
            ) ?? listing.variants[0];
          if (cancelled || !variant) return;
          const size = formatBytes(
            variant.download_size_bytes ?? variant.size_bytes,
          );
          setFolderSizes((sizes) =>
            sizes.get(id) === size ? sizes : new Map(sizes).set(id, size),
          );
        })
        .catch(() => {});
    }
    return () => {
      cancelled = true;
    };
  }, [open, language, hfToken]);
  const [query, setQuery] = useState("");
  const [validating, setValidating] = useState(false);
  const resultsRef = useWheelScrollRef<HTMLDivElement>();
  const debouncedQuery = useDebouncedValue(query.trim());

  const { results, isLoading } = useHubModelSearch(debouncedQuery, {
    task: "automatic-speech-recognition",
    accessToken: hfApiToken(hfToken),
    excludeGguf: true,
    enabled: debouncedQuery.length >= 2,
    keepUnsupportedTags: true,
    ownerScope: "all",
  });

  const pickerModels = useMemo(
    () => sttPickerModels(audioCppModels),
    [audioCppModels],
  );
  const items = useMemo(() => {
    if (!debouncedQuery) {
      const defaults: string[] = pickerModels.filter((model) =>
        isSttModelLanguageCompatible(model, language),
      );
      if (!defaults.includes(value)) {
        defaults.push(value);
      }
      return defaults;
    }
    // The Hub search only finds Whisper repos, so listed models match by name.
    const needle = debouncedQuery.toLowerCase();
    const ids: string[] = pickerModels.filter(
      (model) =>
        (sttModelName(model).toLowerCase().includes(needle) ||
          model.toLowerCase().includes(needle)) &&
        isSttModelLanguageCompatible(model, language),
    );
    for (const result of results) {
      const tags = result.tags?.map((tag) => tag.toLowerCase()) ?? [];
      const isWhisper =
        result.id.toLowerCase().includes("whisper") || tags.includes("whisper");
      const isExactMatch =
        result.id.toLowerCase() === debouncedQuery.toLowerCase();
      if (
        (isExactMatch ||
          (isWhisper &&
            result.pipelineTag === "automatic-speech-recognition")) &&
        isSttModelLanguageCompatible(result.id, language) &&
        !ids.includes(result.id)
      ) {
        ids.push(result.id);
      }
    }
    return ids;
  }, [debouncedQuery, language, pickerModels, results, value]);

  const groupedItems = useMemo(() => {
    const downloaded: string[] = [];
    const available: string[] = [];
    for (const model of items) {
      if (downloadedModels.has(model) || loadedModels.has(model)) {
        downloaded.push(model);
      } else {
        available.push(model);
      }
    }
    // Within downloaded, place currently loaded model(s) first.
    downloaded.sort((a, b) => {
      const aLoaded = loadedModels.has(a) ? 0 : 1;
      const bLoaded = loadedModels.has(b) ? 0 : 1;
      return aLoaded - bLoaded;
    });
    return {
      downloaded,
      available,
      flat: [...downloaded, ...available],
    };
  }, [items, downloadedModels, loadedModels]);

  const selectModel = async (model: string) => {
    if (!isSttModelId(model) || validating) {
      return;
    }
    // The validator checks Transformers Whisper checkpoints; a GGUF audio runtime repo is checked when it loads.
    if (!isCuratedSttModel(model) && sttEngineFor(model) !== "audiocpp") {
      setValidating(true);
      try {
        await validateSttModel(model, hfApiToken(hfToken));
      } catch (error) {
        toast.error(t("settings.voice.dictation.sttModelInvalid"), {
          description: error instanceof Error ? error.message : undefined,
        });
        return;
      } finally {
        setValidating(false);
      }
    }
    onChange(model);
    setOpen(false);
    setQuery("");
  };

  const renderModelRow = (model: string) => {
    const twoLines = sttModelSource(model) !== sttModelName(model);
    const size = sttModelSize(model) || folderSizes.get(model);
    const isLoaded = loadedModels.has(model);
    const isDownloaded = downloadedModels.has(model) || isLoaded;
    return (
      <PickerRow
        key={model}
        onClick={() => void selectModel(model)}
        selected={model === value}
        className={twoLines ? "rounded-md" : undefined}
      >
        <span className="min-w-0 flex-1 truncate">
          <span className="flex items-center gap-1.5 truncate text-xs">
            {isDownloaded ? (
              <Tooltip>
                <TooltipTrigger asChild={true}>
                  <span
                    role="img"
                    aria-label={
                      isLoaded
                        ? t("settings.voice.dictation.sttLoadedBadge")
                        : t("picker.onDevice")
                    }
                    className="inline-flex shrink-0 items-center text-emerald-500"
                  >
                    <HugeiconsIcon
                      icon={CheckmarkCircle02Icon}
                      strokeWidth={2.2}
                      className="size-3.5"
                    />
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  {isLoaded
                    ? t("settings.voice.dictation.sttLoadedBadge")
                    : t("picker.onDevice")}
                </TooltipContent>
              </Tooltip>
            ) : null}
            <span className="truncate" title={sttModelName(model)}>
              {sttModelName(model)}
            </span>
            {!isLoaded && RECOMMENDED_STT_MODELS.has(model) ? (
              <span className="shrink-0 rounded-full bg-emerald-500/12 px-1.5 py-px text-ui-9 font-medium text-emerald-600 dark:bg-emerald-400/15 dark:text-emerald-400">
                {t("settings.voice.dictation.sttRecommended")}
              </span>
            ) : null}
          </span>
          {twoLines ? (
            <span className="mt-0.5 block truncate font-mono text-ui-9 leading-tight text-muted-foreground">
              {sttModelSource(model)}
            </span>
          ) : null}
        </span>
        {size ? (
          <span className="shrink-0 text-ui-10 tabular-nums text-muted-foreground">
            {size}
          </span>
        ) : null}
      </PickerRow>
    );
  };

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (!next) setQuery("");
      }}
    >
      <PopoverTrigger asChild={true}>
        <PickerTrigger
          data-testid="stt-model-trigger"
          aria-label={t("settings.voice.dictation.sttModelLabel")}
          className="w-full"
        >
          <span className="truncate" title={sttModelName(value)}>
            {sttModelName(value)}
          </span>
        </PickerTrigger>
      </PopoverTrigger>
      <PopoverContent align="start" sideOffset={4} className="w-72 gap-0 p-0">
        <div className="relative p-1.5 pb-0.5">
          <HugeiconsIcon
            icon={Search01Icon}
            strokeWidth={2}
            className="text-muted-foreground pointer-events-none absolute top-[calc(50%+2px)] left-4 size-3.5 -translate-y-1/2"
          />
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            data-testid="stt-model-search"
            placeholder={t(
              "settings.voice.dictation.sttModelSearchPlaceholder",
            )}
            className="h-8 pl-8 text-sm"
            autoFocus={true}
            onKeyDown={(event) => {
              if (event.key === "Enter" && groupedItems.flat.length > 0) {
                event.preventDefault();
                void selectModel(groupedItems.flat[0]);
              }
            }}
          />
        </div>
        <div
          ref={resultsRef}
          data-testid="stt-model-results"
          className="max-h-64 overflow-y-auto p-1"
        >
          {(isLoading && debouncedQuery && groupedItems.flat.length === 0) ||
          validating ? (
            <div className="flex items-center gap-2 px-3 py-3 text-xs text-muted-foreground">
              <Spinner className="size-3.5" />
              {validating
                ? t("settings.voice.dictation.sttModelValidating")
                : t("settings.voice.dictation.sttModelSearching")}
            </div>
          ) : groupedItems.flat.length === 0 ? (
            <div className="px-3 py-3 text-xs text-muted-foreground">
              {t("settings.voice.dictation.sttModelNoResults")}
            </div>
          ) : (
            <>
              {groupedItems.downloaded.map(renderModelRow)}
              {groupedItems.available.map(renderModelRow)}
            </>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

function useAudioInputDevices() {
  const t = useT();
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [hasLabels, setHasLabels] = useState(false);

  const refresh = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const inputs = all.filter((d) => d.kind === "audioinput");
      setDevices(inputs);
      setHasLabels(inputs.some((d) => d.label));
    } catch {
      // Enumeration can fail in insecure contexts; leave the list empty.
    }
  }, []);

  useEffect(() => {
    const media = navigator.mediaDevices;
    if (!media?.addEventListener) {
      return;
    }
    let cancelled = false;
    media
      .enumerateDevices()
      .then((all) => {
        if (cancelled) {
          return;
        }
        const inputs = all.filter((device) => device.kind === "audioinput");
        setDevices(inputs);
        setHasLabels(inputs.some((device) => device.label));
      })
      .catch(() => {
        // Enumeration can fail in insecure contexts; leave the list empty.
      });
    media.addEventListener("devicechange", refresh);
    return () => {
      cancelled = true;
      media.removeEventListener("devicechange", refresh);
    };
  }, [refresh]);

  // Labels are hidden until mic permission; open a short stream to get them.
  const requestAccess = useCallback(async () => {
    // Plain http on a LAN address has no mediaDevices.
    if (!navigator.mediaDevices?.getUserMedia) {
      toast.error(t("settings.voice.dictation.micAccessUnsupported"));
      return;
    }
    // The desktop app asks with its own dialog. A saved deny is only retried
    // here because this button is an explicit request to ask again.
    const permission = await readMicrophonePermission();
    if (permission !== "granted") {
      const allowed = await ensureMicrophonePermission("settings", {
        askAgain: permission === "denied",
      });
      if (!allowed) return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: true,
      });
      for (const track of stream.getTracks()) {
        track.stop();
      }
      await refresh();
    } catch {
      // A browser keeps its own saved deny and the app reset cannot touch it,
      // so only the desktop build can promise another prompt.
      toast.error(
        t(
          isTauri
            ? "settings.voice.dictation.micAccessBlockedDesktop"
            : "settings.voice.dictation.micAccessBlocked",
        ),
      );
    }
  }, [refresh, t]);

  return { devices, hasLabels, requestAccess };
}

function useSystemVoices() {
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);

  useEffect(() => {
    if (typeof window === "undefined" || !window.speechSynthesis) return;
    const synth = window.speechSynthesis;
    const load = () => setVoices(synth.getVoices());
    load();
    synth.addEventListener?.("voiceschanged", load);
    return () => synth.removeEventListener?.("voiceschanged", load);
  }, []);

  return voices;
}

export function VoiceTab() {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const micDeviceId = useVoiceSettingsStore((s) => s.micDeviceId);
  const setMicDeviceId = useVoiceSettingsStore((s) => s.setMicDeviceId);
  const dictationEngine = useVoiceSettingsStore((s) => s.dictationEngine);
  const micTarget = useVoiceSettingsStore((s) => s.micTarget);
  const setMicTarget = useVoiceSettingsStore((s) => s.setMicTarget);
  const modelHearsAudio = useChatRuntimeStore(
    (s) =>
      !s.modelLoading &&
      s.models.find((model) => model.id === s.params.checkpoint)
        ?.hasAudioInput === true,
  );
  const setDictationEngine = useVoiceSettingsStore((s) => s.setDictationEngine);
  const sttModel = useVoiceSettingsStore((s) => s.sttModel);
  const setSttModel = useVoiceSettingsStore((s) => s.setSttModel);
  const sttGgufVariant = useVoiceSettingsStore((s) => s.sttGgufVariant);
  const setSttGgufVariant = useVoiceSettingsStore((s) => s.setSttGgufVariant);
  // The quant a pinned package folder row runs; null leaves the row's resident or default one.
  const sttVariant = sttModelVariant(sttModel, sttGgufVariant);
  const sttDevicePreference = useVoiceSettingsStore((s) => s.sttDevice);
  const setSttDevicePreference = useVoiceSettingsStore((s) => s.setSttDevice);
  const sttContextLength = useVoiceSettingsStore((s) => s.sttContextLength);
  const setSttContextLength = useVoiceSettingsStore((s) => s.setSttContextLength);
  const sttProviderId = useVoiceSettingsStore((s) => s.sttProviderId);
  const setSttProviderId = useVoiceSettingsStore((s) => s.setSttProviderId);
  const sttProviderModel = useVoiceSettingsStore((s) => s.sttProviderModel);
  const setSttProviderModel = useVoiceSettingsStore(
    (s) => s.setSttProviderModel,
  );
  const dictationLanguage = useVoiceSettingsStore((s) => s.dictationLanguage);
  const setDictationLanguage = useVoiceSettingsStore(
    (s) => s.setDictationLanguage,
  );
  const sttKeepAliveSeconds = useVoiceSettingsStore(
    (s) => s.sttKeepAliveSeconds,
  );
  const setSttKeepAliveSeconds = useVoiceSettingsStore(
    (s) => s.setSttKeepAliveSeconds,
  );
  const maxRecentDictations = useVoiceSettingsStore(
    (s) => s.maxRecentDictations,
  );
  const setMaxRecentDictations = useVoiceSettingsStore(
    (s) => s.setMaxRecentDictations,
  );
  const recentDictationsCount = useVoiceSettingsStore(
    (s) => s.recentDictations.length,
  );
  const syncUserNameToDictionary = useVoiceSettingsStore(
    (s) => s.syncUserNameToDictionary,
  );
  const displayName = useUserProfileStore((s) => s.displayName);
  const nickname = useUserProfileStore((s) => s.nickname);
  // Keep the default vocabulary's name entries in step with Profile.
  useEffect(() => {
    syncUserNameToDictionary(displayName, nickname);
  }, [displayName, nickname, syncUserNameToDictionary]);
  const ttsEnabled = useVoiceSettingsStore((s) => s.ttsEnabled);
  const setTtsEnabled = useVoiceSettingsStore((s) => s.setTtsEnabled);
  const autoReadAloud = useVoiceSettingsStore((s) => s.autoReadAloud);
  const setAutoReadAloud = useVoiceSettingsStore((s) => s.setAutoReadAloud);
  const ttsEngine = useVoiceSettingsStore((s) => s.ttsEngine);
  const setTtsEngine = useVoiceSettingsStore((s) => s.setTtsEngine);
  const ttsVoiceURI = useVoiceSettingsStore((s) => s.ttsVoiceURI);
  const setTtsVoiceURI = useVoiceSettingsStore((s) => s.setTtsVoiceURI);
  const ttsStudioVoiceId = useVoiceSettingsStore((s) => s.ttsStudioVoiceId);
  const setTtsStudioVoiceId = useVoiceSettingsStore(
    (s) => s.setTtsStudioVoiceId,
  );
  const ttsStudioBuiltinVoices = useVoiceSettingsStore(
    (s) => s.ttsStudioBuiltinVoices,
  );
  const setTtsStudioBuiltinVoice = useVoiceSettingsStore(
    (s) => s.setTtsStudioBuiltinVoice,
  );
  const ttsStudioBuiltinFamilies = useVoiceSettingsStore(
    (s) => s.ttsStudioBuiltinFamilies,
  );
  const ttsStudioLastModel = useVoiceSettingsStore((s) => s.ttsStudioLastModel);
  const savedVoices = useAudioVoicesStore((s) => s.voices);
  const savedVoicesListed = useAudioVoicesStore((s) => s.loaded && !s.error);
  const ttsProviderId = useVoiceSettingsStore((s) => s.ttsProviderId);
  const setTtsProviderId = useVoiceSettingsStore((s) => s.setTtsProviderId);
  const ttsProviderModel = useVoiceSettingsStore((s) => s.ttsProviderModel);
  const setTtsProviderModel = useVoiceSettingsStore(
    (s) => s.setTtsProviderModel,
  );
  const ttsProviderVoice = useVoiceSettingsStore((s) => s.ttsProviderVoice);
  const setTtsProviderVoice = useVoiceSettingsStore(
    (s) => s.setTtsProviderVoice,
  );
  const connections = useExternalProvidersStore((s) => s.providers);
  const ttsConnections = useMemo(
    () =>
      connections.filter((connection) => servesMediaRequests(connection)),
    [connections],
  );
  const hasSelectedTtsConnection = ttsConnections.some(
    (connection) => connection.id === ttsProviderId,
  );
  const ttsRate = useVoiceSettingsStore((s) => s.ttsRate);
  const setTtsRate = useVoiceSettingsStore((s) => s.setTtsRate);
  const ttsPitch = useVoiceSettingsStore((s) => s.ttsPitch);
  const setTtsPitch = useVoiceSettingsStore((s) => s.setTtsPitch);
  const ttsVolume = useVoiceSettingsStore((s) => s.ttsVolume);
  const setTtsVolume = useVoiceSettingsStore((s) => s.setTtsVolume);
  const sttConnections = ttsConnections;
  const hasSttConnections = sttConnections.length > 0;
  const hasSelectedSttConnection = sttConnections.some(
    (connection) => connection.id === sttProviderId,
  );

  const navigate = useNavigate();
  const { devices, hasLabels, requestAccess } = useAudioInputDevices();
  const rawVoices = useSystemVoices();
  const voices = useMemo(
    () => curateSystemVoices(rawVoices, ttsVoiceURI, dictationLanguage),
    [rawVoices, ttsVoiceURI, dictationLanguage],
  );
  const [previewing, setPreviewing] = useState(false);
  // A studio preview generates the whole clip before it plays; separate from `previewing`
  // so the wait shows as work.
  const [preparingPreview, setPreparingPreview] = useState(false);
  const [subpage, setSubpage] = useState<"main" | "recents" | "dictionary">(
    "main",
  );
  const [selectedDictationId, setSelectedDictationId] = useState<string | null>(
    null,
  );

  // Mouse back/forward navigates the Voice subpages (main -> history/details or
  // dictionary). The settings dialog handles tab history when this stack is empty.
  type VoiceView = {
    subpage: "main" | "recents" | "dictionary";
    selected: string | null;
  };
  const voiceViewRef = useRef<VoiceView>({
    subpage: "main",
    selected: null,
  });
  const voicePastRef = useRef<VoiceView[]>([]);
  const voiceFutureRef = useRef<VoiceView[]>([]);
  const suppressVoiceHistoryRef = useRef(false);

  useEffect(() => {
    const previous = voiceViewRef.current;
    if (
      previous.subpage === subpage &&
      previous.selected === selectedDictationId
    ) {
      return;
    }
    if (suppressVoiceHistoryRef.current) {
      suppressVoiceHistoryRef.current = false;
      voiceViewRef.current = { subpage, selected: selectedDictationId };
      return;
    }
    voicePastRef.current.push(previous);
    voiceFutureRef.current = [];
    voiceViewRef.current = { subpage, selected: selectedDictationId };
  }, [subpage, selectedDictationId]);

  useEffect(() => {
    const onHistory = (event: Event) => {
      const detail = (
        event as CustomEvent<{
          direction: "back" | "forward";
          handled: boolean;
        }>
      ).detail;
      if (!detail) return;
      if (detail.direction === "back") {
        const previous = voicePastRef.current.pop();
        if (!previous) return;
        detail.handled = true;
        suppressVoiceHistoryRef.current = true;
        voiceFutureRef.current.push(voiceViewRef.current);
        voiceViewRef.current = previous;
        setSubpage(previous.subpage);
        setSelectedDictationId(previous.selected);
        return;
      }
      const next = voiceFutureRef.current.pop();
      if (!next) return;
      detail.handled = true;
      suppressVoiceHistoryRef.current = true;
      voicePastRef.current.push(voiceViewRef.current);
      voiceViewRef.current = next;
      setSubpage(next.subpage);
      setSelectedDictationId(next.selected);
    };
    window.addEventListener("settings-history", onHistory);
    return () => window.removeEventListener("settings-history", onHistory);
  }, []);

  useEffect(() => {
    if (sttProviderId && !hasSelectedSttConnection) {
      setSttProviderId("");
    }
  }, [hasSelectedSttConnection, setSttProviderId, sttProviderId]);

  // A deleted connection would otherwise stay selected and every read aloud would
  // post the stale id, so drop it the way the dictation selection does.
  useEffect(() => {
    if (ttsProviderId && !hasSelectedTtsConnection) {
      setTtsProviderId("");
    }
  }, [hasSelectedTtsConnection, setTtsProviderId, ttsProviderId]);

  const modelSttSupported = StudioModelDictationAdapter.isSupported();
  const ttsSupported = StudioSpeechSynthesisAdapter.isSupported();
  const browserVoice = StudioSpeechSynthesisAdapter.systemVoicesSupported();
  const [linuxVoice, setLinuxVoice] = useState<boolean | null>(() =>
    !browserVoice && canProbeLinuxVoice() ? null : false,
  );
  useEffect(() => {
    if (browserVoice) return;
    let active = true;
    void linuxVoiceAvailable().then((available) => {
      if (active) setLinuxVoice(available);
    });
    return () => { active = false; };
  }, [browserVoice]);
  const systemTtsSupported = browserVoice || linuxVoice !== false;
  const effectiveTtsEngine: TtsEngine =
    ttsEngine === "system" && !systemTtsSupported ? "studio" : ttsEngine;

  useEffect(() => {
    if (effectiveTtsEngine === "studio") {
      void useAudioVoicesStore.getState().refresh();
    }
  }, [effectiveTtsEngine]);

  const [audioModels, setAudioModels] = useState<AudioApiModel[]>([]);
  const [multiModelMode, setMultiModelMode] = useState<MultiModelMode | null>(
    null,
  );
  const [savingMultiModel, setSavingMultiModel] = useState(false);
  useEffect(() => {
    if (effectiveTtsEngine !== "studio") return;
    let stale = false;
    loadMultiModelMode(t("settings.resources.modelMemory.loadError")).then(
      (mode) => {
        if (!stale) setMultiModelMode(mode);
      },
      () => {},
    );
    const stop = watchAudioModels(listOpenAIAudioModels, setAudioModels);
    return () => {
      stale = true;
      stop();
    };
  }, [effectiveTtsEngine, t]);
  const loadedTtsModel = loadedSpeechModelId(
    audioModels,
    Boolean(ttsStudioVoiceId),
  );
  const builtinTarget = builtinVoiceTarget(audioModels, ttsStudioLastModel);
  const builtinVoices = builtinTarget.voices;
  const builtinVoiceFamily =
    builtinTarget.family ??
    (builtinVoiceFor(ttsStudioBuiltinFamilies, builtinTarget.model) || null);
  const ttsStudioBuiltinVoice = builtinVoiceFor(
    ttsStudioBuiltinVoices,
    builtinTarget.model,
  );
  const selectStudioVoice = (value: string) =>
    applyStudioVoicePick(value, builtinTarget, {
      setTtsStudioVoiceId,
      setTtsStudioBuiltinVoice,
    });
  const keepBothLoaded = async () => {
    setSavingMultiModel(true);
    try {
      const mode = await updateMultiModelMode(
        "fit",
        t("settings.resources.modelMemory.saveError"),
      );
      setMultiModelMode(mode);
      syncKeepModelsLoaded(mode);
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : t("settings.resources.modelMemory.saveError"),
      );
    } finally {
      setSavingMultiModel(false);
    }
  };

  // A deleted voice would stay selected and fail every read aloud.
  const hasSelectedStudioVoice = savedVoices.some(
    (voice) => voice.id === ttsStudioVoiceId,
  );
  useEffect(() => {
    if (!ttsStudioVoiceId || !savedVoicesListed || hasSelectedStudioVoice) {
      return;
    }
    let cancelled = false;
    void useAudioVoicesStore
      .getState()
      .confirmGone(ttsStudioVoiceId)
      .then((gone) => {
        if (gone && !cancelled) setTtsStudioVoiceId("");
      });
    return () => {
      cancelled = true;
    };
  }, [
    hasSelectedStudioVoice,
    savedVoicesListed,
    setTtsStudioVoiceId,
    ttsStudioVoiceId,
  ]);

  // Track the local STT phase without fetching model weights.
  type SttPhase =
    | "idle"
    | "checking"
    | "on-demand"
    | "unavailable"
    | "loading"
    | "ready"
    | "error";
  type SttDownloadAvailability =
    | "checking"
    | "missing"
    | "downloaded"
    | "error";
  const [sttPhase, setSttPhase] = useState<SttPhase>("idle");
  const [sttDevice, setSttDevice] = useState<string | null>(null);
  const [sttYieldedGpu, setSttYieldedGpu] = useState(false);
  const [whisperCppProblem, setWhisperCppProblem] =
    useState<WhisperCppProblem | null>(null);
  const [statusNonce, setStatusNonce] = useState(0);
  const [sttUnloading, setSttUnloading] = useState(false);
  const isLocalEngine = dictationEngine === "model";
  const isCustomEngine = dictationEngine === "custom";
  // The model decides the backend: curated ids run GGML through whisper.cpp,
  // custom repos run through Transformers.
  // Progress of the selected engine's model download, from /stt/status.
  const [sttDownload, setSttDownload] = useState<SttDownloadStatus | null>(null);
  // Every engine's downloaded models, for the picker's on-device dots.
  const [downloadedSttModels, setDownloadedSttModels] = useState<
    ReadonlySet<string>
  >(() => new Set());
  // Currently loaded STT models across all engines, for the picker's Loaded badge and Eject & Load button.
  const [loadedSttModels, setLoadedSttModels] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [audioCppSttModels, setAudioCppSttModels] = useState<
    readonly string[]
  >([]);
  // Model whose download this tab watched; completion auto-loads it.
  const watchedDownloadRef = useRef<string | null>(null);
  // On first open, reflect a model another surface already has resident.
  const residentSyncedRef = useRef(false);
  // The quant this tab started downloading; an adopted transfer's quant is unknown.
  const startedDownloadRef = useRef<{
    model: string;
    variant: string | null;
  } | null>(null);
  // Lets an unpinned Select show the quant dictation would run.
  const [sttLoadedVariant, setSttLoadedVariant] = useState<string | null>(null);
  const [sttVariantListing, setSttVariantListing] = useState<{
    model: string;
    listing: GgufVariantsResponse;
  } | null>(null);
  const [sttListingNonce, setSttListingNonce] = useState(0);

  const autoLoadSttModel = useCallback(
    async (model: string, variant: string | null = null) => {
      setSttPhase("loading");
      try {
        await loadSttModel(model, undefined, undefined, undefined, variant);
      } catch {
        // Not downloaded or engine busy: the status poll resets the phase.
      } finally {
        setStatusNonce((nonce) => nonce + 1);
      }
    },
    [],
  );
  const sttRepoId = getSttModelRepo(sttModel);
  const hfToken = useHfTokenStore((state) => state.token);
  // biome-ignore lint/correctness/useExhaustiveDependencies: sttListingNonce is the refetch trigger once a quant lands.
  useEffect(() => {
    if (
      !isLocalEngine ||
      !(isAudioCppFolderId(sttModel) || /-gguf$/i.test(sttModel))
    )
      return;
    let cancelled = false;
    listGgufVariants(sttModel, hfApiToken(hfToken))
      .then((listing) => {
        if (!cancelled) setSttVariantListing({ model: sttModel, listing });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isLocalEngine, sttModel, hfToken, sttListingNonce]);
  // Downloaded packs first, so the installed TinyASR quant is the first choice.
  const sttVariants = (
    sttVariantListing?.model === sttModel
      ? sttVariantListing.listing.variants
      : []
  )
    .slice()
    .sort(
      (a, b) =>
        Number(b.downloaded === true) - Number(a.downloaded === true),
    );
  const shownSttVariant = sttShownVariant(
    sttVariant,
    sttLoadedVariant,
    sttVariantListing?.model === sttModel ? sttVariantListing.listing : null,
  );
  const shownSttLabel = ggufVariantDisplayLabel(
    sttVariants.find((variant) => variant.quant === shownSttVariant) ?? {
      quant: shownSttVariant ?? "",
    },
  );
  const [sttDownloadStarting, setSttDownloadStarting] = useState(false);
  const [sttDownloadAvailability, setSttDownloadAvailability] = useState<{
    repoId: string;
    state: SttDownloadAvailability;
  }>({ repoId: "", state: "checking" });
  const rowSttDownloadAvailability =
    downloadedSttModels.has(sttModel) ||
    (sttRepoId && downloadedSttModels.has(sttRepoId))
      ? "downloaded"
      : sttDownloadAvailability.repoId === sttRepoId
        ? sttDownloadAvailability.state
        : "checking";
  // Status knows rows, not quants: a pinned quant of a row with another one cached is missing, or
  // failed when its download did, as a row's would.
  const effectiveSttDownloadAvailability =
    rowSttDownloadAvailability === "downloaded" &&
    sttVariant &&
    sttVariantListing?.model === sttModel &&
    !sttListedQuantDownloaded(sttVariantListing.listing, sttVariant)
      ? sttDownload?.error
        ? "error"
        : "missing"
      : rowSttDownloadAvailability;
  useEffect(() => {
    if (!isLocalEngine || !modelSttSupported) {
      return;
    }
    let cancelled = false;
    let pollTimer: number | null = null;
    const schedulePoll = (ms: number) => {
      if (cancelled) return;
      if (pollTimer !== null) window.clearTimeout(pollTimer);
      pollTimer = window.setTimeout(() => {
        pollTimer = null;
        if (!cancelled) setStatusNonce((n) => n + 1);
      }, ms);
    };
    void (async () => {
      // Only surface "checking" on the first poll; background refreshes keep
      // the last phase so the status line doesn't flicker while polling.
      setSttPhase((phase) => (phase === "idle" ? "checking" : phase));
      try {
        const status = await fetchSttStatus(statusNonce, sttModel);
        if (cancelled) return;
        const engines = [
          status.transformers,
          status.gguf,
          status.mtmd,
          status.audiocpp,
        ];
        const allDownloaded = new Set(
          engines.flatMap((engine) => engine?.downloaded_models ?? []),
        );
        const allLoaded = new Set(
          engines
            .map((engine) => engine?.loaded_model)
            .filter((m): m is string => typeof m === "string" && !!m),
        );
        setDownloadedSttModels(allDownloaded);
        setLoadedSttModels(allLoaded);

        if (!residentSyncedRef.current) {
          const resident = engines
            .map((engine) => engine?.loaded_model)
            .find(
              (model): model is string =>
                typeof model === "string" &&
                model.length > 0 &&
                isSttModelId(model),
            );
          residentSyncedRef.current = true;
          if (resident && resident !== sttModel && !allLoaded.has(sttModel)) {
            // A model loaded from Transcribe or another surface should be the
            // one this picker shows, not the last saved preference.
            setSttModel(resident);
            return;
          }
        }

        setAudioCppSttModels(
          (status.audiocpp?.downloaded_models ?? []).filter(
            (model) => sttEngineFor(model) === "audiocpp",
          ),
        );
        // Without whisper-server, curated models run via Transformers; mtmd and audio.cpp never fall back.
        setWhisperCppProblem(whisperCppFallbackReason(status, sttModel));
        const engineStatus = sttEngineStatusFor(status, sttModel);
        if (
          !engineStatus?.available &&
          !allLoaded.has(sttModel) &&
          !(sttRepoId && allLoaded.has(sttRepoId))
        ) {
          setSttPhase("unavailable");
          return;
        }
        if (!engineStatus) {
          setSttPhase(allLoaded.has(sttModel) ? "ready" : "unavailable");
          return;
        }

        const loadedEngine = engines.find(
          (e) =>
            e?.loaded_model === sttModel ||
            (sttRepoId && e?.loaded_model === sttRepoId),
        );
        const rowLoaded = loadedEngine !== undefined;
        setSttLoadedVariant(
          rowLoaded ? (loadedEngine.loaded_variant ?? null) : null,
        );
        // A pinned quant is ready only when that quant is resident.
        const loaded =
          rowLoaded &&
          (!sttVariant || loadedEngine.loaded_variant === sttVariant);

        const isModelDownloaded =
          allDownloaded.has(sttModel) ||
          (sttRepoId ? allDownloaded.has(sttRepoId) : false) ||
          engines.some(
            (e) =>
              e?.downloaded_models?.includes(sttModel) ||
              (sttRepoId && e?.downloaded_models?.includes(sttRepoId)),
          );

        const download = engineStatus?.download ?? {
          downloading: false,
          model: null,
          bytes_done: 0,
          bytes_total: 0,
          error: null,
        };
        setSttDownload(download);
        setSttDownloadAvailability({
          repoId: sttRepoId,
          state: isModelDownloaded
            ? "downloaded"
            : download.error
              ? "error"
              : "missing",
        });
        if (download.downloading) {
          // Adopt a transfer that outlived the page that started it.
          if (
            download.model &&
            !isTrackingSttDownload(
              download.model,
              undefined,
              download.download_id,
            )
          ) {
            trackSttDownload(download.model, {
              // Saved keys already encode their quant; only folder rows carry one.
              ggufVariant: sttModelVariant(
                download.model,
                download.variant ?? "",
              ),
              downloadId: download.download_id,
            });
          }
          watchedDownloadRef.current = download.model;
          // Keep the status line fresh.
          schedulePoll(800);
        } else {
          const finished = watchedDownloadRef.current;
          watchedDownloadRef.current = null;
          const started = startedDownloadRef.current;
          startedDownloadRef.current = null;
          // Only the quant that landed may load: a quant picked meanwhile is not on disk.
          const landedPinned =
            started?.model === finished
              ? started.variant === sttVariant
              : sttVariant === null;
          if (finished === sttModel && isAudioCppFolderId(sttModel)) {
            // The cached listing still has this quant as not downloaded.
            invalidateGgufVariantsCache(sttModel);
            setSttListingNonce((nonce) => nonce + 1);
          }
          if (
            finished === sttModel &&
            engineStatus.downloaded_models.includes(sttModel) &&
            !loaded &&
            landedPinned
          ) {
            void autoLoadSttModel(sttModel, sttVariant);
            return;
          }
        }
        if (engineStatus.loading) {
          setSttPhase("loading");
          schedulePoll(600);
          return;
        }
        if (loaded && !engineStatus.loading) {
          setSttDevice(engineStatus.device);
          setSttYieldedGpu(engineStatus.yielded_gpu === true);
          setSttPhase("ready");
          if (engineStatus.keep_alive_seconds > 0) {
            schedulePoll(
              Math.max(
                5000,
                Math.min(engineStatus.keep_alive_seconds * 1000, 15_000),
              ),
            );
          }
          return;
        }
        // Merely opening settings or selecting local STT never downloads or
        // loads a model. Loading begins from Load or when recording starts.
        setSttDevice(null);
        setSttPhase("on-demand");
      } catch {
        if (!cancelled) setSttPhase("error");
      }
    })();
    return () => {
      cancelled = true;
      if (pollTimer !== null) window.clearTimeout(pollTimer);
    };
  }, [
    isLocalEngine,
    sttModel,
    sttVariant,
    sttRepoId,
    modelSttSupported,
    statusNonce,
    autoLoadSttModel,
  ]);

  const downloadingThisModel =
    isLocalEngine &&
    sttDownload?.downloading === true &&
    sttDownload.model === sttModel;

  // Pressing Download is the confirmation. The prompt is for the paths that
  // never asked for one, like the mic finding nothing on disk.
  const beginSttDownload = async () => {
    setSttDownloadStarting(true);
    try {
      const download = await startSttDownload(
        sttModel,
        hfApiToken(hfToken),
        undefined,
        sttVariant,
      );
      trackSttDownload(sttModel, {
        ggufVariant: sttVariant,
        downloadId: download.download_id,
      });
      startedDownloadRef.current = { model: sttModel, variant: sttVariant };
      // Nudge a re-poll, since none is scheduled and the tab would keep showing Download.
      setStatusNonce((nonce) => nonce + 1);
    } catch (error) {
      toast.error(t("settings.voice.dictation.sttDownloadFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setSttDownloadStarting(false);
    }
  };

  const otherLoadedSttModel = useMemo(() => {
    for (const loadedModel of loadedSttModels) {
      if (loadedModel !== sttModel) return loadedModel;
    }
    if (
      loadedSttModels.has(sttModel) &&
      sttVariant &&
      sttLoadedVariant &&
      sttLoadedVariant !== sttVariant
    ) {
      return sttModel;
    }
    return null;
  }, [loadedSttModels, sttModel, sttVariant, sttLoadedVariant]);

  const warmSttModel = async () => {
    setSttPhase("loading");
    try {
      if (otherLoadedSttModel) {
        await unloadSttModel().catch(() => {});
      }
      await loadSttModel(sttModel, undefined, undefined, undefined, sttVariant);
      setStatusNonce((nonce) => nonce + 1);
    } catch (error) {
      setSttPhase("error");
      toast.error(t("settings.voice.dictation.sttModelFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };

  const releaseSttModel = async () => {
    setSttUnloading(true);
    try {
      await unloadSttModel();
      setStatusNonce((nonce) => nonce + 1);
    } catch (error) {
      toast.error(t("settings.voice.dictation.sttModelFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setSttUnloading(false);
    }
  };

  // The action sits beside the model picker, not on its own line, so the row
  // reads as one control: pick a model, then download/eject/load it.
  const sttModelAction =
    sttPhase === "unavailable" ? (
      <Button
        variant="ghost"
        className="h-8 shrink-0 px-2.5 text-xs"
        onClick={() => setStatusNonce((nonce) => nonce + 1)}
      >
        {t("settings.voice.dictation.sttRetry")}
      </Button>
    ) : effectiveSttDownloadAvailability === "error" ? (
      <Button
        variant="ghost"
        className="h-8 shrink-0 px-2.5 text-xs"
        disabled={downloadingThisModel || sttDownloadStarting}
        // Restart: the sidecar error is sticky until a new start(), so
        // re-polling alone never clears it.
        onClick={() => void beginSttDownload()}
      >
        {t("settings.voice.dictation.sttRetry")}
      </Button>
    ) : effectiveSttDownloadAvailability === "missing" ? (
      <Button
        variant="outline"
        className="h-8 shrink-0 px-2.5 text-xs"
        disabled={downloadingThisModel || sttDownloadStarting}
        onClick={() => void beginSttDownload()}
      >
        {downloadingThisModel || sttDownloadStarting ? (
          <Spinner className="mr-1" />
        ) : null}
        {t("settings.voice.dictation.sttDownload")}
      </Button>
    ) : effectiveSttDownloadAvailability === "downloaded" ? (
      sttPhase === "ready" ? (
        <Button
          variant="outline"
          className="h-8 shrink-0 px-2.5 text-xs"
          disabled={sttUnloading}
          onClick={releaseSttModel}
        >
          {sttUnloading ? <Spinner className="mr-1" /> : null}
          {sttUnloading
            ? t("settings.voice.dictation.sttUnloading")
            : t("settings.voice.dictation.sttEject")}
        </Button>
      ) : sttPhase === "loading" || sttPhase === "checking" ? (
        <Button
          variant="outline"
          size="icon-sm"
          className="size-8 shrink-0"
          disabled={true}
          aria-label={t("settings.voice.dictation.sttLoadingModel")}
        >
          <Spinner />
        </Button>
      ) : (
        <Button
          variant="outline"
          className="h-8 shrink-0 px-2.5 text-xs"
          onClick={warmSttModel}
        >
          {sttPhase === "error"
            ? t("settings.voice.dictation.sttRetry")
            : otherLoadedSttModel
              ? t("settings.voice.dictation.sttEjectAndLoad")
              : t("settings.voice.dictation.sttLoad")}
        </Button>
      )
    ) : null;

  // Keep an item for an unplugged saved mic so the value stays visible.
  const knownMic = devices.some((d) => d.deviceId === micDeviceId);

  const previewAudioRef = useRef<HTMLAudioElement | null>(null);
  const previewAbortRef = useRef<AbortController | null>(null);
  // Mirrors `previewing` so unmount cleanup can tell whether this tab owns
  // the current speechSynthesis utterance; read-aloud shares the global
  // synthesizer and must not be cancelled by merely closing settings.
  const previewingRef = useRef(false);
  // A studio preview must not cancel an unrelated chat read-aloud.
  const systemPreviewRef = useRef<ReturnType<StudioSpeechSynthesisAdapter["speak"]> | null>(null);
  const markPreviewing = useCallback((value: boolean) => {
    previewingRef.current = value;
    setPreviewing(value);
    // Every exit from the generate await clears previewing, so clear both here.
    if (!value) setPreparingPreview(false);
  }, []);

  const releasePreviewAudio = useCallback(() => {
    if (previewAudioRef.current) {
      previewAudioRef.current.pause();
      releaseTtsAudioUrl(previewAudioRef.current.src);
      // removeAttribute, not `src = ""`: an empty src fires a media error toasting "preview failed".
      previewAudioRef.current.removeAttribute("src");
      previewAudioRef.current = null;
    }
  }, []);

  const stopPreview = useCallback(() => {
    if (!previewingRef.current) return;
    const systemPreview = systemPreviewRef.current;
    systemPreviewRef.current = null;
    systemPreview?.cancel();
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    releasePreviewAudio();
    markPreviewing(false);
  }, [markPreviewing, releasePreviewAudio]);

  const previewTts = async () => {
    if (!ttsSupported) return;
    // Ref, not state: a double-click before rerender still reads previewing
    // as false and would start a second request that orphans the first.
    if (previewingRef.current) {
      stopPreview();
      return;
    }
    if (effectiveTtsEngine !== "system") {
      const controller = new AbortController();
      previewAbortRef.current = controller;
      markPreviewing(true);
      setPreparingPreview(true);
      try {
        const generate =
          effectiveTtsEngine === "custom"
            ? generateCustomTtsAudio
            : generateStudioTtsAudio;
        const url = await generate(TTS_PREVIEW_TEXT, controller.signal);
        if (controller.signal.aborted) {
          releaseTtsAudioUrl(url);
          return;
        }
        setPreparingPreview(false);
        const audio = new Audio(url);
        audio.playbackRate = ttsRate;
        audio.volume = ttsVolume;
        // Some browsers reset playbackRate once metadata loads.
        audio.addEventListener("loadedmetadata", () => {
          audio.playbackRate = ttsRate;
        });
        audio.addEventListener("ended", () => {
          releasePreviewAudio();
          markPreviewing(false);
        });
        audio.addEventListener("error", () => {
          releasePreviewAudio();
          markPreviewing(false);
          toast.error(t("settings.voice.readAloud.previewFailed"));
        });
        previewAudioRef.current = audio;
        await audio.play();
      } catch (error) {
        if (!controller.signal.aborted) {
          toast.error(
            error instanceof Error
              ? error.message
              : t("settings.voice.readAloud.previewFailed"),
          );
        }
        releasePreviewAudio();
        markPreviewing(false);
      }
      return;
    }
    const preview = new StudioSpeechSynthesisAdapter().speak(TTS_PREVIEW_TEXT);
    systemPreviewRef.current = preview;
    markPreviewing(true);
    preview.subscribe(() => {
      if (preview.status.type === "ended" && systemPreviewRef.current === preview) {
        systemPreviewRef.current = null;
        markPreviewing(false);
      }
    });
  };

  // Stop any preview playback when the tab unmounts.
  useEffect(() => stopPreview, [stopPreview]);
  const sounding = previewing && !preparingPreview;
  useEffect(
    () => (sounding ? soundStarted(stopPreview) : undefined),
    [sounding, stopPreview],
  );

  if (subpage === "recents") {
    return (
      <RecentDictationsView
        selectedId={selectedDictationId}
        onSelect={setSelectedDictationId}
        onBack={() => {
          setSelectedDictationId(null);
          setSubpage("main");
        }}
      />
    );
  }

  if (subpage === "dictionary") {
    return <DictationDictionaryView onBack={() => setSubpage("main")} />;
  }

  return (
    <div className="settings-page">
      <header className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold font-heading">
          {t("settings.voice.title")}
        </h1>
        <p className="text-xs text-muted-foreground">
          {t("settings.voice.description")}
        </p>
      </header>

      <VoiceTypingSettingsSection />

      <SettingsSection title={t("settings.voice.dictation.sectionTitle")}>
        <SettingsRow
          label={t("settings.voice.dictation.micTargetLabel")}
          description={
            !modelHearsAudio
              ? t("settings.voice.dictation.micTargetModelUnavailable")
              : micTarget === "model"
                ? t("settings.voice.dictation.micTargetModelDescription")
                : t("settings.voice.dictation.micTargetAsrDescription")
          }
        >
          <Select
            value={micTarget}
            onValueChange={(value) =>
              setMicTarget(value === "model" ? "model" : "asr")
            }
          >
            <SelectTrigger
              data-testid="mic-target-trigger"
              aria-label={t("settings.voice.dictation.micTargetLabel")}
              className="w-56"
              size="sm"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="asr">
                {t("settings.voice.dictation.micTargetAsr")}
              </SelectItem>
              <SelectItem
                value="model"
                data-testid="mic-target-model"
                disabled={!modelHearsAudio && micTarget !== "model"}
              >
                {t("settings.voice.dictation.micTargetModel")}
              </SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>
        <SettingsRow
          label={t("settings.voice.dictation.engineLabel")}
          description={
            dictationEngine === "model"
              ? t("settings.voice.dictation.engineModelDescription")
              : dictationEngine === "custom"
                ? t("settings.voice.dictation.engineCustomDescription")
                : t("settings.voice.dictation.engineBrowserDescription")
          }
        >
          <Select
            value={dictationEngine}
            onValueChange={(value) => {
              const next =
                value === "model"
                  ? "model"
                  : value === "custom"
                    ? "custom"
                    : "browser";
              if (next !== dictationEngine) {
                if (dictationEngine === "model") {
                  void unloadSttModel().catch(() => {});
                }
                if (next === "model") {
                  setSttPhase("checking");
                  setSttDownload(null);
                }
              }
              setDictationEngine(next);
            }}
          >
            <SelectTrigger
              data-testid="dictation-engine-trigger"
              aria-label={t("settings.voice.dictation.engineLabel")}
              className="w-56"
              size="sm"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {isTauri ? null : (
                <SelectItem value="browser">
                  {t("settings.voice.dictation.engineBrowser")}
                </SelectItem>
              )}
              <SelectItem value="model" data-testid="dictation-engine-model">
                {t("settings.voice.dictation.engineModel")}
              </SelectItem>
              <SelectItem
                value="custom"
                data-testid="dictation-engine-custom"
              >
                {t("settings.voice.dictation.engineCustom")}
              </SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>

        {isCustomEngine ? (
          <>
            <SettingsRow
              label={t("settings.voice.dictation.connectionLabel")}
              description={t("settings.voice.dictation.connectionDescription")}
            >
              <Select
                value={hasSelectedSttConnection ? sttProviderId : undefined}
                onValueChange={setSttProviderId}
                disabled={!hasSttConnections}
              >
                <SelectTrigger
                  aria-label={t("settings.voice.dictation.connectionLabel")}
                  className="w-56"
                  size="sm"
                >
                  <SelectValue
                    placeholder={t(
                      hasSttConnections
                        ? "settings.voice.dictation.connectionPlaceholder"
                        : "settings.voice.dictation.connectionEmpty",
                    )}
                  />
                </SelectTrigger>
                <SelectContent>
                  {sttConnections.map((connection) => (
                    <SelectItem key={connection.id} value={connection.id}>
                      {connection.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </SettingsRow>
            <SettingsRow
              label={t("settings.voice.dictation.customModelLabel")}
              description={t("settings.voice.dictation.customModelDescription")}
            >
              <Input
                value={sttProviderModel}
                onChange={(event) => setSttProviderModel(event.target.value)}
                placeholder="whisper-1"
                aria-label={t("settings.voice.dictation.customModelLabel")}
                className="w-56"
              />
            </SettingsRow>
          </>
        ) : null}

        {isLocalEngine ? (
          modelSttSupported ? (
            <SettingsRow
              label={t("settings.voice.dictation.sttModelLabel")}
              description={
                sttVariants.length > 1
                  ? t("settings.voice.dictation.sttQuantDescription")
                  : t("settings.voice.dictation.sttModelDescription")
              }
            >
              <div className="flex w-56 flex-col gap-1.5">
                <div className="flex w-full items-center gap-1.5">
                  <div className="min-w-0 flex-1">
                    <SttModelPicker
                      value={sttModel}
                      language={dictationLanguage}
                      downloadedModels={downloadedSttModels}
                      loadedModels={loadedSttModels}
                      audioCppModels={audioCppSttModels}
                      onChange={(next) => {
                        setSttModel(next);
                        const nextRepo = getSttModelRepo(next);
                        if (
                          loadedSttModels.has(next) ||
                          (nextRepo && loadedSttModels.has(nextRepo))
                        ) {
                          setSttPhase("ready");
                        } else if (
                          downloadedSttModels.has(next) ||
                          (nextRepo && downloadedSttModels.has(nextRepo))
                        ) {
                          setSttPhase("on-demand");
                          setSttDownloadAvailability({
                            repoId: nextRepo,
                            state: "downloaded",
                          });
                          // Selecting a downloaded model should make it the
                          // resident one, not leave the previous model loaded.
                          const variant = sttModelVariant(
                            next,
                            useVoiceSettingsStore.getState().sttGgufVariant,
                          );
                          void autoLoadSttModel(next, variant);
                        }
                      }}
                    />
                  </div>
                  {sttModelAction}
                </div>
                {/* Only models with a downloaded quant offer a picker; downloaded rows sort first. */}
                {sttVariants.some((variant) => variant.downloaded) ? (
                  // Bound to the pin: picking the running quant must save it, or an idle unload drops back to another one.
                  <Select
                    value={sttVariant ?? shownSttVariant ?? ""}
                    onValueChange={(next) => {
                      setSttGgufVariant(next);
                      // TinyASR packs require a language from the pack; Auto sends none.
                      const pack = /^tinyasr-([a-z]+(?:-[a-z]+)*)-/i.exec(next)?.[1]?.split("-");
                      if (!pack?.length) return;
                      const current = dictationLanguage.split("-", 1)[0].toLowerCase();
                      if (!pack.includes(current)) {
                        const locales: Record<string, string> = {
                          hi: "hi-IN", mr: "mr-IN", ur: "ur-PK", en: "en-US",
                          ru: "ru-RU", uk: "uk-UA", es: "es-ES", fr: "fr-FR",
                          de: "de-DE", it: "it-IT", pt: "pt-BR", fa: "fa-IR",
                          ar: "ar-SA", pl: "pl-PL", cs: "cs-CZ", sk: "sk-SK",
                          tr: "tr-TR", az: "az-AZ", id: "id-ID", ms: "ms-MY",
                          km: "km-KH", uz: "uz-UZ",
                        };
                        const first = pack[0];
                        setDictationLanguage(locales[first] ?? `${first}-${first.toUpperCase()}`);
                      }
                    }}
                  >
                    <SelectTrigger
                      data-testid="stt-quant-trigger"
                      aria-label={t("settings.voice.dictation.sttQuantLabel")}
                      className="w-full font-mono text-xs"
                      size="sm"
                    >
                      {/* Unpinned, the value is "" and Radix renders the placeholder. */}
                      <SelectValue placeholder={shownSttLabel}>
                        {shownSttLabel}
                      </SelectValue>
                    </SelectTrigger>
                    <SelectContent align="end">
                      {sttVariants.map((variant) => (
                        <SelectItem
                          key={variant.quant}
                          value={variant.quant}
                          className="[&>span:last-child]:w-full [&>span:last-child]:justify-between"
                        >
                          <span className="flex items-center gap-1.5 font-mono text-xs whitespace-nowrap">
                            {variant.downloaded ? (
                              <span
                                role="img"
                                aria-label={t("picker.onDevice")}
                                className="size-[calc(5px*var(--ui-space-scale,1))] shrink-0 rounded-full bg-status-success"
                              />
                            ) : (
                              <span className="size-[calc(5px*var(--ui-space-scale,1))] shrink-0" />
                            )}
                            {variant.quant === (shownSttVariant ?? sttVariant) ? (
                              <HugeiconsIcon icon={MenuTickIcon} className="size-3 shrink-0 text-primary" />
                            ) : null}
                            {ggufVariantDisplayLabel(variant)}
                          </span>
                          <span className="text-ui-10 tabular-nums whitespace-nowrap text-muted-foreground">
                            {formatBytes(
                              variant.download_size_bytes ?? variant.size_bytes,
                            )}
                          </span>
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                ) : null}
                {whisperCppProblem ? (
                  <p
                    data-testid="stt-whisper-cpp-fallback"
                    className="text-xs text-muted-foreground"
                  >
                    {t(WHISPER_CPP_NOTICE[whisperCppProblem])}
                    {/* The desktop app has no such command. */}
                    {whisperCppProblem === "incomplete" && !isTauri
                      ? ` ${t("settings.voice.dictation.sttWhisperCppRepair")}`
                      : null}
                  </p>
                ) : null}
              </div>
            </SettingsRow>
          ) : (
            <SettingsRow
              label={t("settings.voice.dictation.sttModelLabel")}
              description={t("settings.voice.dictation.sttModelUnsupported")}
            />
          )
        ) : null}

        {isLocalEngine && modelSttSupported ? (
          <>
            <SettingsRow
              label={t("settings.voice.dictation.sttDeviceLabel")}
              description={
                sttDevicePreference === "cpu"
                  ? t("settings.voice.dictation.sttDeviceCpuDescription")
                  : sttDevicePreference === "gpu"
                    ? t("settings.voice.dictation.sttDeviceGpuDescription")
                    : sttYieldedGpu && sttPhase === "ready"
                      ? `${t("settings.voice.dictation.sttDeviceBesideChat")}${
                          SLOW_ON_CPU.test(sttModel)
                            ? ` ${t("settings.voice.dictation.sttDeviceSlowOnCpu")}`
                            : ""
                        }`
                      : t("settings.voice.dictation.sttDeviceAutoDescription")
              }
            >
              <Select
                value={sttDevicePreference}
                onValueChange={(value) => {
                  const next = value as SttDevice;
                  if (next === sttDevicePreference) return;
                  // Scoped to spare another surface's model; wait:false spares a decoding dictation.
                  void unloadSttModel(sttEngineFor(sttModel), sttModel, {
                    wait: false,
                  }).catch(() => {});
                  setSttPhase("on-demand");
                  setSttDevice(null);
                  setSttDevicePreference(next);
                }}
              >
                <SelectTrigger
                  data-testid="stt-device-trigger"
                  aria-label={t("settings.voice.dictation.sttDeviceLabel")}
                  className="w-56"
                  size="sm"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto" data-testid="stt-device-auto">
                    {t("settings.voice.dictation.sttDeviceAuto")}
                  </SelectItem>
                  <SelectItem value="gpu" data-testid="stt-device-gpu">
                    {t("settings.voice.dictation.sttDeviceGpu")}
                  </SelectItem>
                  <SelectItem value="cpu" data-testid="stt-device-cpu">
                    {t("settings.voice.dictation.sttDeviceCpu")}
                  </SelectItem>
                </SelectContent>
              </Select>
            </SettingsRow>

            <SettingsRow
              label={t("settings.voice.dictation.sttKeepAliveLabel")}
              description={t(
                "settings.voice.dictation.sttKeepAliveDescription",
              )}
            >
              <Select
                value={String(sttKeepAliveSeconds)}
                onValueChange={(value) => {
                  const seconds = Number(value);
                  setSttKeepAliveSeconds(seconds);
                  void keepSttModelAlive(
                    sttEngineFor(sttModel),
                    sttModel,
                    seconds,
                  ).catch(() => {});
                }}
              >
                <SelectTrigger
                  data-testid="stt-keep-alive-trigger"
                  aria-label={t("settings.voice.dictation.sttKeepAliveLabel")}
                  className="w-56"
                  size="sm"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {STT_KEEP_ALIVE_OPTIONS.map((seconds) => (
                    <SelectItem key={seconds} value={String(seconds)}>
                      {seconds === 0
                        ? t("settings.voice.dictation.sttKeepAliveNever")
                        : seconds === 3600
                          ? t("settings.voice.dictation.sttKeepAliveOneHour")
                          : t("settings.voice.dictation.sttKeepAliveMinutes", {
                              minutes: Math.round(seconds / 60),
                            })}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </SettingsRow>
          </>
        ) : null}

        {isLocalEngine && modelSttSupported && MTMD_STT_MODELS.has(sttModel) ? (
          <SettingsRow
            label={t("settings.voice.dictation.sttContextLabel")}
            description={
              sttContextLength === 0
                ? t("settings.voice.dictation.sttContextAutoDescription")
                : t("settings.voice.dictation.sttContextFixedDescription")
            }
          >
            <Select
              value={String(sttContextLength)}
              onValueChange={(value) => {
                const next = normalizeSttContextLength(Number(value));
                if (next === sttContextLength) return;
                // Keep an active transcription; the next request applies the new preference.
                void unloadSttModel(sttEngineFor(sttModel), sttModel, {
                  wait: false,
                }).catch(() => {});
                setSttPhase("on-demand");
                setSttContextLength(next);
              }}
            >
              <SelectTrigger
                data-testid="stt-context-trigger"
                aria-label={t("settings.voice.dictation.sttContextLabel")}
                className="w-56"
                size="sm"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="0" data-testid="stt-context-auto">
                  {t("settings.voice.dictation.sttContextAuto")}
                </SelectItem>
                {STT_CONTEXT_LENGTHS.map((length) => (
                  <SelectItem key={length} value={String(length)}>
                    {t("settings.voice.dictation.sttContextTokens", {
                      count: length.toLocaleString(),
                    })}
                  </SelectItem>
                ))}
                {sttContextLength > 0 &&
                !STT_CONTEXT_LENGTHS.some((length) => length === sttContextLength) ? (
                  <SelectItem value={String(sttContextLength)}>
                    {t("settings.voice.dictation.sttContextTokens", {
                      count: sttContextLength.toLocaleString(),
                    })}
                  </SelectItem>
                ) : null}
              </SelectContent>
            </Select>
          </SettingsRow>
        ) : null}

        <SettingsRow
          label={t("settings.voice.dictation.microphoneLabel")}
          description={
            hasLabels
              ? micDeviceId !== "default"
                ? t("settings.voice.dictation.microphoneFallbackHint")
                : t("settings.voice.dictation.microphoneDescription")
              : t("settings.voice.dictation.microphoneGrantDescription")
          }
        >
          {hasLabels ? (
            <Select value={micDeviceId} onValueChange={setMicDeviceId}>
              <SelectTrigger
                aria-label={t("settings.voice.dictation.microphoneLabel")}
                className="min-w-56 max-w-72"
                size="sm"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="default">
                  {t("settings.voice.dictation.systemDefault")}
                </SelectItem>
                {devices
                  .filter((d) => d.deviceId && d.deviceId !== "default")
                  .map((d, i) => (
                    <SelectItem key={d.deviceId} value={d.deviceId}>
                      {d.label ||
                        t("settings.voice.dictation.microphoneFallbackName", {
                          index: i + 1,
                        })}
                    </SelectItem>
                  ))}
                {!knownMic && micDeviceId !== "default" ? (
                  <SelectItem value={micDeviceId}>
                    {t("settings.voice.dictation.savedMicDisconnected")}
                  </SelectItem>
                ) : null}
              </SelectContent>
            </Select>
          ) : (
            <Button variant="outline" size="sm" onClick={requestAccess}>
              <MicIcon className="mr-1.5 size-3.5" />
              {t("settings.voice.dictation.allowMicrophone")}
            </Button>
          )}
        </SettingsRow>

        <SettingsRow
          label={t("settings.voice.dictation.languageLabel")}
          description={
            dictationLanguage === "romanized"
              ? t("settings.voice.dictation.languageRomanizedDescription")
              : t("settings.voice.dictation.languageDescription")
          }
        >
          <Select
            value={dictationLanguage}
            onValueChange={setDictationLanguage}
          >
            <SelectTrigger
              aria-label={t("settings.voice.dictation.languageLabel")}
              className="min-w-56 max-w-72"
              size="sm"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {DICTATION_LANGUAGES.map(({ value, label }) => (
                <SelectItem key={value} value={value}>
                  {value === "auto"
                    ? t(
                        isCustomEngine
                          ? "settings.voice.dictation.languageAutoDetect"
                          : "settings.voice.dictation.languageAuto",
                      )
                    : label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </SettingsRow>

        <SettingsRow
          label={t("settings.voice.dictionary.manageLabel")}
          description={t("settings.voice.dictionary.sectionDescription")}
        >
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              syncUserNameToDictionary();
              setSubpage("dictionary");
            }}
          >
            {t("settings.voice.dictionary.manage")}
          </Button>
        </SettingsRow>

        <SettingsRow
          label={t("settings.voice.recents.manageLabel")}
          description={t("settings.voice.recents.sectionDescription")}
        >
          <div className="flex items-center gap-2">
            <Select
              value={String(maxRecentDictations)}
              onValueChange={(value) => setMaxRecentDictations(Number(value))}
            >
              <SelectTrigger
                data-testid="recent-dictations-limit-trigger"
                aria-label={t("settings.voice.recents.manageLabel")}
                className="w-36"
                size="sm"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {RECENT_DICTATION_LIMIT_OPTIONS.map((limit) => (
                  <SelectItem key={limit} value={String(limit)}>
                    {limit === 0
                      ? t("settings.voice.recents.limitOff")
                      : t("settings.voice.recents.limitCount", {
                          count: limit,
                        })}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {maxRecentDictations > 0 || recentDictationsCount > 0 ? (
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setSelectedDictationId(null);
                  setSubpage("recents");
                }}
              >
                {t("settings.voice.recents.manage")}
              </Button>
            ) : null}
          </div>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.voice.readAloud.sectionTitle")}>
        {ttsSupported ? (
          <>
            <SettingsRow
              label={t("settings.voice.readAloud.buttonLabel")}
              description={t("settings.voice.readAloud.buttonDescription")}
            >
              <Switch checked={ttsEnabled} onCheckedChange={setTtsEnabled} />
            </SettingsRow>

            <SettingsRow
              label={t("settings.voice.readAloud.autoLabel")}
              description={t("settings.voice.readAloud.autoDescription")}
            >
              <Switch
                checked={autoReadAloud}
                onCheckedChange={setAutoReadAloud}
              />
            </SettingsRow>

            <SettingsRow
              label={t("settings.voice.readAloud.engineLabel")}
              description={
                effectiveTtsEngine === "studio"
                  ? t("settings.voice.readAloud.engineStudioDescription")
                  : effectiveTtsEngine === "custom"
                    ? t("settings.voice.readAloud.engineCustomDescription")
                    : t("settings.voice.readAloud.engineSystemDescription")
              }
            >
              <Select
                value={effectiveTtsEngine}
                onValueChange={(value) =>
                  setTtsEngine(
                    value === "studio" || value === "custom" ? value : "system",
                  )
                }
              >
                <SelectTrigger
                  aria-label={t("settings.voice.readAloud.engineLabel")}
                  className="min-w-56 max-w-72"
                  size="sm"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {systemTtsSupported ? (
                    <SelectItem value="system">
                      {t("settings.voice.readAloud.engineSystem")}
                    </SelectItem>
                  ) : null}
                  <SelectItem value="studio">
                    {t("settings.voice.readAloud.engineStudio")}
                  </SelectItem>
                  <SelectItem value="custom">
                    {t("settings.voice.readAloud.engineCustom")}
                  </SelectItem>
                </SelectContent>
              </Select>
            </SettingsRow>

            {effectiveTtsEngine === "custom" ? (
              <>
                <SettingsRow
                  label={t("settings.voice.readAloud.connectionLabel")}
                  description={t(
                    "settings.voice.readAloud.connectionDescription",
                  )}
                >
                  <Select
                    value={hasSelectedTtsConnection ? ttsProviderId : ""}
                    onValueChange={setTtsProviderId}
                    disabled={ttsConnections.length === 0}
                  >
                    <SelectTrigger
                      aria-label={t("settings.voice.readAloud.connectionLabel")}
                      className="min-w-56 max-w-72"
                      size="sm"
                    >
                      <SelectValue
                        placeholder={t(
                          "settings.voice.readAloud.connectionPlaceholder",
                        )}
                      />
                    </SelectTrigger>
                    <SelectContent>
                      {ttsConnections.map((connection) => (
                        <SelectItem key={connection.id} value={connection.id}>
                          {connection.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </SettingsRow>
                <SettingsRow
                  label={t("settings.voice.readAloud.customModelLabel")}
                >
                  <Input
                    value={ttsProviderModel}
                    onChange={(e) => setTtsProviderModel(e.target.value)}
                    placeholder="kokoro"
                    className="h-8 w-56 max-w-72"
                    aria-label={t("settings.voice.readAloud.customModelLabel")}
                  />
                </SettingsRow>
                <SettingsRow
                  label={t("settings.voice.readAloud.voiceLabel")}
                  description={t(
                    "settings.voice.readAloud.customVoiceDescription",
                  )}
                >
                  <Input
                    value={ttsProviderVoice}
                    onChange={(e) => setTtsProviderVoice(e.target.value)}
                    placeholder="alloy"
                    className="h-8 w-56 max-w-72"
                    aria-label={t("settings.voice.readAloud.voiceLabel")}
                  />
                </SettingsRow>
              </>
            ) : effectiveTtsEngine === "studio" ? (
              <>
                <SettingsRow
                  label={t("settings.voice.readAloud.modelLabel")}
                  description={
                    loadedTtsModel
                      ? t("settings.voice.readAloud.modelLoaded", {
                          model: audioModelLabel(loadedTtsModel),
                        })
                      : t("settings.voice.readAloud.modelDescription")
                  }
                >
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      useSettingsDialogStore.getState().closeDialog();
                      // Audio keeps the mode it was left in, so name the TTS task.
                      void navigate({
                        to: "/audio",
                        search: { task: "text-to-speech" },
                      });
                    }}
                  >
                    <HugeiconsIcon
                      icon={AiSpeechIcon}
                      className="mr-1.5 size-3.5"
                    />
                    {t("settings.voice.readAloud.openAudioAction")}
                  </Button>
                </SettingsRow>
                {/* Owner only: a managed account's save is refused. */}
                {multiModelMode === "off" && isOwner ? (
                  <SettingsRow
                    label={t("settings.voice.readAloud.keepBothLabel")}
                    description={t(
                      "settings.voice.readAloud.keepBothDescription",
                    )}
                  >
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={savingMultiModel}
                      onClick={() => void keepBothLoaded()}
                    >
                      {t("settings.voice.readAloud.keepBothAction")}
                    </Button>
                  </SettingsRow>
                ) : null}
                <SettingsRow
                  label={t("settings.voice.readAloud.voiceLabel")}
                  description={t(
                    "settings.voice.readAloud.studioVoiceDescription",
                  )}
                >
                  <Select
                    value={studioVoiceValue(
                      ttsStudioVoiceId,
                      ttsStudioBuiltinVoice,
                    )}
                    onValueChange={selectStudioVoice}
                  >
                    <SelectTrigger
                      aria-label={t("settings.voice.readAloud.voiceLabel")}
                      className="min-w-56 max-w-72"
                      size="sm"
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="max-h-[min(--spacing(72),var(--radix-select-content-available-height))]">
                      <SelectItem value="model">
                        {t("settings.voice.readAloud.studioVoiceDefault")}
                      </SelectItem>
                      {builtinVoices.map((voice) => (
                        <SelectItem key={voice} value={`builtin:${voice}`}>
                          {audioVoiceLabel(voice, builtinVoiceFamily)}
                        </SelectItem>
                      ))}
                      {ttsStudioBuiltinVoice &&
                      !builtinVoices.includes(ttsStudioBuiltinVoice) ? (
                        <SelectItem value={`builtin:${ttsStudioBuiltinVoice}`}>
                          {audioVoiceLabel(ttsStudioBuiltinVoice, builtinVoiceFamily)}
                        </SelectItem>
                      ) : null}
                      {savedVoices.length > 0 ? <SelectSeparator /> : null}
                      {savedVoices.map((voice) => (
                        <SelectItem key={voice.id} value={`saved:${voice.id}`}>
                          {voice.name}
                        </SelectItem>
                      ))}
                      {/* Keep the stored choice visible until the list loads. */}
                      {ttsStudioVoiceId && !hasSelectedStudioVoice ? (
                        <SelectItem value={`saved:${ttsStudioVoiceId}`}>
                          {t("settings.voice.readAloud.studioVoiceSaved")}
                        </SelectItem>
                      ) : null}
                    </SelectContent>
                  </Select>
                </SettingsRow>
              </>
            ) : (
              <SettingsRow
                label={t("settings.voice.readAloud.voiceLabel")}
                description={t("settings.voice.readAloud.voiceDescription")}
              >
                <Select value={browserVoice ? ttsVoiceURI : "default"} onValueChange={setTtsVoiceURI} disabled={!browserVoice}>
                  <SelectTrigger
                    aria-label={t("settings.voice.readAloud.voiceLabel")}
                    className="min-w-56 max-w-72"
                    size="sm"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="max-h-[min(--spacing(72),var(--radix-select-content-available-height))]">
                    <SelectItem value="default">
                      {t("settings.voice.dictation.systemDefault")}
                    </SelectItem>
                    {voices.map((voice) => (
                      <SelectItem key={voice.voiceURI} value={voice.voiceURI}>
                        {voice.name} ({voice.lang})
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </SettingsRow>
            )}

            <SettingsRow
              label={t("settings.voice.readAloud.speedLabel")}
              description={`${ttsRate.toFixed(2)}x`}
            >
              <Slider
                value={[ttsRate]}
                min={0.5}
                max={2}
                step={0.05}
                onValueChange={([v]) => v !== undefined && setTtsRate(v)}
                className="w-56"
                aria-label={t("settings.voice.readAloud.speedLabel")}
              />
            </SettingsRow>

            {effectiveTtsEngine === "system" && (
              <SettingsRow
                label={t("settings.voice.readAloud.pitchLabel")}
                description={`${ttsPitch.toFixed(2)}`}
              >
                <Slider
                  value={[ttsPitch]}
                  min={0}
                  max={2}
                  step={0.05}
                  onValueChange={([v]) => v !== undefined && setTtsPitch(v)}
                  className="w-56"
                  aria-label={t("settings.voice.readAloud.pitchLabel")}
                />
              </SettingsRow>
            )}

            <SettingsRow
              label={t("settings.voice.readAloud.volumeLabel")}
              description={`${Math.round(ttsVolume * 100)}%`}
            >
              <Slider
                value={[ttsVolume]}
                min={0}
                max={1}
                step={0.05}
                onValueChange={([v]) => v !== undefined && setTtsVolume(v)}
                className="w-56"
                aria-label={t("settings.voice.readAloud.volumeLabel")}
              />
            </SettingsRow>

            <SettingsRow
              label={t("settings.voice.readAloud.previewLabel")}
              description={t("settings.voice.readAloud.previewDescription")}
            >
              <Button
                variant="outline"
                size="sm"
                onClick={() => void previewTts()}
                disabled={effectiveTtsEngine === "system" && !browserVoice && linuxVoice === null}
              >
                {preparingPreview ? (
                  <>
                    <Spinner
                      className="mr-1.5 size-3.5"
                      label={t("settings.voice.readAloud.preparingAction")}
                    />
                    {t("settings.voice.readAloud.preparingAction")}
                  </>
                ) : previewing ? (
                  <>
                    <HugeiconsIcon
                      icon={StopIcon}
                      className="mr-1.5 size-3 animate-pulse fill-current text-destructive"
                    />
                    {t("settings.voice.readAloud.stopAction")}
                  </>
                ) : (
                  <>
                    <HugeiconsIcon
                      icon={Volume02Icon}
                      className="mr-1.5 size-3.5"
                    />
                    {t("settings.voice.readAloud.previewAction")}
                  </>
                )}
              </Button>
            </SettingsRow>
          </>
        ) : (
          <SettingsRow
            label={t("settings.voice.readAloud.ttsLabel")}
            description={t("settings.voice.readAloud.notSupported")}
          />
        )}
      </SettingsSection>
    </div>
  );
}
