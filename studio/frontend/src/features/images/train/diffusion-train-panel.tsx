// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type DragEvent,
  type ReactNode,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";

import {
  PlusSignIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { FolderAddIcon } from "@/lib/folder-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { Settings01Icon, TestTubeOutlineIcon } from "@/lib/hugeicons-derived";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { DiffusionRunProgress } from "./diffusion-run-progress";
import { stepGuidanceText } from "./step-guidance";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { Input } from "@/components/ui/input";
import { NumberInput } from "@/components/ui/number-input";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { TrainingSeriesPoint } from "@/features/training";
// eslint-disable-next-line no-restricted-imports -- matches images-page.tsx's token access
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { keepSame } from "@/lib/keep-same";
import { cn } from "@/lib/utils";
import {
  getCachedUploadLimitLabel,
  loadUploadLimitSettings,
} from "@/features/settings/api/upload-limit";
import { isTauri } from "@/lib/api-base";
import { toast } from "@/lib/toast";

import {
  type DiffusionDatasetExample,
  type DiffusionTrainableFamily,
  type DiffusionTrainingInfo,
  type DiffusionTrainingRunDetail,
  type DiffusionTrainingRunSummary,
  datasetItemCount,
  getDiffusionTrainingInfo,
  getDiffusionTrainingRun,
  listDiffusionDatasetExamples,
  listDiffusionDatasetImages,
  listDiffusionTrainingRuns,
  startDiffusionTraining,
  stopDiffusionTraining,
  uploadDiffusionDataset,
} from "../api";
import { DatasetLabelingGrid, LabelingGridToggle } from "./dataset-labeling-grid";
import {
  DATASET_CLIP_EXTS,
  DATASET_FILE_ACCEPT,
  DATASET_IMAGE_EXTS,
  chunkDatasetUpload,
  datasetNamesForCreation,
  existingDatasetName,
  existingStemClash,
  filesFromDataTransfer,
  freeDatasetName,
  isDatasetContinuation,
  keepingCaptions,
  metadataKeyedOnSubfolders,
  oversizedChunk,
  destinationName,
  replacedCaptions,
  replacedItems,
  selectDatasetFiles,
} from "./dataset-files";
import { DatasetShowcase } from "./dataset-showcase";
import { DiffusionCharts } from "./diffusion-charts";
import { MAX_SAMPLE_PROMPTS, parseSamplePrompts } from "./diffusion-samples";
import { DiffusionSamples } from "./diffusion-samples-view";
import {
  ExampleDatasetCards,
  runExampleImport,
  shortExampleLabel,
} from "./example-dataset-cards";
import {
  buildDiffusionResumePayload,
} from "./resume-diffusion-run";
import {
  catalogFileName,
  type DiffusionDeployRun,
  diffusionDeployRequest,
  liveDeployRun,
  resolveDiffusionTrainingBase,
} from "./diffusion-train-deploy";
import type { AdapterDeployRequest } from "../stores/image-workflow-store";
import { resolveDiffusionTrainingFacts } from "./diffusion-train-family-facts";
import {
  type DiffusionBlockSwapMode,
  diffusionBlockSwapApplies,
  diffusionBlockSwapPayload,
  diffusionBlockSwapSummary,
} from "./diffusion-block-swap";
import { useSystemInfo } from "@/hooks/use-system";
import { diffusionTrainGuideUrl } from "./diffusion-train-guides";
import { diffusionTrainingProgress } from "./diffusion-train-progress";
import { runningTrainingSelection, trainingRunSelection } from "./diffusion-train-restore";
import {
  FIRST_FAMILY,
  type TrainPage,
  offeredFamilies,
  trainsOnClips,
} from "./train-families";
import { usePlatformStore } from "@/config/env";
import { MAX_UPLOAD_IMAGE_SIDE } from "@/lib/image-fit";
import { fitDatasetPhotos } from "./fit-dataset-photos";
import { useDiffusionTrainingStatus } from "./use-diffusion-training-status";
import { type LrScheduler, lrSchedulePreset } from "./diffusion-train-lr-schedule";
import {
  MediaGenerationPresetControl,
  type TrainingPresetParams,
  useMediaGenerationPresets,
} from "@/features/generation-presets";

type FamilyPreset = {
  name: string;
  label: string;
  base_repos: string[];
  defaults: {
    rank: number;
    lr: number;
    resolution: number;
    steps?: number;
    // Both or neither: a warmup count is inert under "constant".
    lrScheduler?: LrScheduler;
    lrWarmupSteps?: number;
  };
  vram_note: string;
  gated?: boolean;
  params?: string;
  qlora_vram_gb?: number | null;
  note?: string;
  base_specs?: DiffusionTrainableFamily["base_specs"];
  is_video?: boolean;
};

const VIDEO_PRESETS: FamilyPreset[] = [
  {
    name: FIRST_FAMILY.video,
    label: "LTX-2.5",
    base_repos: ["Lightricks/LTX-2.5-Diffusers"],
    defaults: {
      rank: 32,
      lr: 0.0001,
      resolution: 512,
      lrScheduler: "constant_with_warmup",
      lrWarmupSteps: 20,
    },
    vram_note: "",
    params: "22B",
    qlora_vram_gb: 24,
    note: "Learns a look from still images, not motion.",
    is_video: true,
  },
];

const FAMILY_PRESETS: FamilyPreset[] = [
  {
    name: "flux.1",
    label: "FLUX.1-dev (12B)",
    base_repos: ["black-forest-labs/FLUX.1-dev"],
    defaults: { rank: 16, lr: 0.0001, resolution: 512 },
    vram_note: "Gated: needs its license and your HF token.",
    gated: true,
    params: "12B",
    qlora_vram_gb: 16,
  },
  {
    name: "qwen-image",
    label: "Qwen-Image (20B)",
    base_repos: ["unsloth/Qwen-Image-2512-unsloth-bnb-4bit", "Qwen/Qwen-Image"],
    defaults: { rank: 16, lr: 0.00005, resolution: 512 },
    vram_note: "The biggest: needs a large GPU. Start at 512px.",
    params: "20B",
    qlora_vram_gb: 24,
    note: "The heaviest option. Start at 512px.",
  },
  {
    name: "z-image",
    label: "Z-Image (6B)",
    base_repos: [
      "unsloth/Z-Image-Turbo-unsloth-bnb-4bit",
      "Tongyi-MAI/Z-Image-Turbo",
      "Tongyi-MAI/Z-Image",
    ],
    defaults: { rank: 16, lr: 0.0001, resolution: 768 },
    vram_note: "The smallest and fastest. A good first pick.",
    params: "6B",
    qlora_vram_gb: 12,
    note: "The smallest and fastest. A good first pick.",
  },
  {
    name: "sdxl",
    label: "SDXL (U-Net)",
    base_repos: ["stabilityai/stable-diffusion-xl-base-1.0", "stabilityai/sdxl-turbo"],
    defaults: { rank: 16, lr: 0.0001, resolution: 1024 },
    vram_note: "The classic. Fine at 1024px.",
    qlora_vram_gb: 12,
    note: "The classic. Fine at 1024px.",
  },
];

const CUSTOM_BASE = "__custom__";
const UPLOAD_DATASET = "__upload__";
// The backend rejects dense base precisions for a bnb-4bit repo.
const DENSE_PRECISIONS = new Set(["bf16", "int8", "fp8", "mxfp8"]);
// Mirrors the backend repo_is_prequantized heuristic.
function repoIsPrequantized(baseModel: string): boolean {
  const name = baseModel.toLowerCase();
  return (
    name.includes("bnb-4bit") ||
    name.includes("-4bit") ||
    name.includes("int4") ||
    name.includes("nf4")
  );
}
const EXAMPLE_PREFIX = "example:";

function datasetItemLabel(d: { image_count: number; clip_count?: number }): string {
  const clips = d.clip_count ?? 0;
  const total = d.image_count + clips;
  const noun = clips === 0 ? "image" : d.image_count === 0 ? "clip" : "item";
  return `${total} ${noun}${total === 1 ? "" : "s"}`;
}
// min-w-0: a long option would otherwise widen the grid column.
const selectClass =
  "h-8 w-full min-w-0 text-xs *:data-[slot=select-value]:min-w-0 *:data-[slot=select-value]:truncate";
// grid-cols-1 + min-w-0 let the cell shrink; a bare `grid` overflows the next column.
const fieldClass = "grid grid-cols-1 min-w-0 gap-2";

function FolderPickButton({
  disabled,
  onPick,
}: {
  disabled: boolean;
  onPick: () => void;
}) {
  const t = useT();
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <Button
          type="button"
          size="icon"
          variant="outline"
          aria-label={t("imageTrain.addFolderAria")}
          className="size-8 shrink-0"
          onClick={onPick}
          disabled={disabled}
        >
          <HugeiconsIcon icon={FolderAddIcon} className="size-3.5" />
        </Button>
      </TooltipTrigger>
      <TooltipContent>{t("imageTrain.addFolderTooltip")}</TooltipContent>
    </Tooltip>
  );
}

function FieldLabel({
  hint,
  children,
}: {
  hint?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="flex min-w-0 items-center gap-1">
      <Label className="block min-w-0 truncate text-xs">{children}</Label>
      {hint ? <InfoHint>{hint}</InfoHint> : null}
    </div>
  );
}

function FamilyFacts({ family, baseModel }: { family?: FamilyPreset; baseModel?: string }) {
  const t = useT();
  if (!family) return null;
  const facts = resolveDiffusionTrainingFacts(family, baseModel);
  const hasChips = Boolean(facts.params || facts.qlora_vram_gb || facts.gated);
  if (!hasChips) {
    return family.vram_note ? (
      <p className="text-ui-11 leading-snug text-muted-foreground">
        {family.vram_note}
      </p>
    ) : null;
  }
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-center gap-1.5">
        {facts.params ? (
          <Badge variant="secondary" className="font-normal">
            {facts.params}
          </Badge>
        ) : null}
        {facts.qlora_vram_gb != null ? (
          <Badge variant="secondary" className="font-normal">
            {t("imageTrain.qloraVramBadge", { gb: facts.qlora_vram_gb })}
          </Badge>
        ) : null}
        {facts.gated ? (
          <Badge
            variant="secondary"
            className="bg-muted font-normal text-muted-foreground"
          >
            {t("imageTrain.gatedBadge")}
          </Badge>
        ) : null}
      </div>
      {(facts.gated || facts.note) && (
        <p className="text-ui-11 leading-snug text-muted-foreground">
          {facts.gated ? t("imageTrain.gatedHint") : null}
          {facts.gated && facts.note ? " " : null}
          {facts.note}
        </p>
      )}
    </div>
  );
}

function mergeFamilies(reported?: DiffusionTrainableFamily[]): FamilyPreset[] {
  if (!reported || reported.length === 0) return FAMILY_PRESETS;
  const byName = new Map(reported.map((f) => [f.name, f]));
  const merged: FamilyPreset[] = FAMILY_PRESETS.map((p) => {
    const r = byName.get(p.name);
    if (!r) return p;
    byName.delete(p.name);
    return {
      name: p.name,
      label: r.label || p.label,
      base_repos: r.base_repos?.length ? r.base_repos : p.base_repos,
      defaults: {
        rank: r.defaults?.lora_rank ?? p.defaults.rank,
        lr: r.defaults?.learning_rate ?? p.defaults.lr,
        resolution: r.defaults?.resolution ?? p.defaults.resolution,
        ...(r.defaults?.train_steps ? { steps: r.defaults.train_steps } : {}),
        // No preset fallback: a reported family owns its ramp outright.
        ...lrSchedulePreset(r.defaults),
      },
      vram_note: r.vram_note || p.vram_note,
      gated: r.gated ?? p.gated,
      base_specs: r.base_specs,
      // A backend reporting any chip owns the whole set, so presets never mix with live values.
      ...(r.params != null || r.qlora_vram_gb != null || r.note != null
        ? {
            params: r.params ?? "",
            qlora_vram_gb: r.qlora_vram_gb ?? null,
            note: r.note ?? "",
          }
        : { params: p.params, qlora_vram_gb: p.qlora_vram_gb, note: p.note }),
    };
  });
  for (const r of byName.values()) {
    merged.push({
      name: r.name,
      label: r.label || r.name,
      base_repos: r.base_repos ?? [],
      defaults: {
        rank: r.defaults?.lora_rank ?? 16,
        lr: r.defaults?.learning_rate ?? 0.0001,
        resolution: r.defaults?.resolution ?? 768,
        ...(r.defaults?.train_steps ? { steps: r.defaults.train_steps } : {}),
        ...lrSchedulePreset(r.defaults),
      },
      vram_note: r.vram_note ?? "",
      gated: r.gated ?? false,
      params: r.params ?? "",
      qlora_vram_gb: r.qlora_vram_gb ?? null,
      note: r.note ?? "",
      base_specs: r.base_specs,
      is_video: r.is_video,
    });
  }
  return merged;
}

function TrainingPresetControl({
  defaultParams,
  currentParams,
  applyParams,
  readyRef,
  onReady,
}: {
  defaultParams: TrainingPresetParams;
  currentParams: TrainingPresetParams;
  applyParams: (params: TrainingPresetParams) => TrainingPresetParams;
  readyRef: { current: boolean };
  onReady: () => void;
}) {
  const presets = useMediaGenerationPresets({
    kind: "training",
    defaultParams,
    currentParams,
    applyParams,
    restoreWorkingParams: false,
  });
  useEffect(() => {
    readyRef.current = presets.presetsReady;
    if (presets.presetsReady) onReady();
  }, [presets.presetsReady, readyRef, onReady]);
  return (
    <MediaGenerationPresetControl
      kind="training"
      presets={presets.presets}
      activePreset={presets.activePreset}
      ready={presets.presetsReady}
      hasUnsavedChanges={presets.hasUnsavedChanges}
      onSelect={presets.selectPreset}
      onSave={presets.savePreset}
      onDelete={presets.deletePreset}
    />
  );
}

function SettingsScroller({ children }: { children: ReactNode }) {
  const { attach, onScroll, className } = useScrollFades();
  return (
    <div
      ref={attach}
      onScroll={onScroll}
      className={cn(
        "hover-scrollbar panel-scroll-fade-action flex min-h-0 flex-1 flex-col gap-5 overflow-x-hidden pb-6 pl-0.5 pr-8 pt-[calc(42px*var(--ui-space-scale,1))] @[50rem]:overflow-y-auto",
        className,
      )}
    >
      {children}
    </div>
  );
}

interface DiffusionTrainPanelProps {
  active: boolean;
  page?: TrainPage;
  loadedFamily?: string | null;
  loadedBaseRepo?: string | null;
  familyName: string;
  onFamilyNameChange: (name: string) => void;
  baseChoice: string;
  onBaseChoiceChange: (repo: string) => void;
  onFamiliesChange?: (families: FamilyPreset[]) => void;
  modelPicked?: boolean;
  // One owner per store: Video keeps its Train panel mounted, and two would race the saved selection.
  savedPresets?: boolean;
  onTrainingComplete?: () => void;
  onDeploy?: (args: AdapterDeployRequest) => void;
  onDeployVideo?: (args: AdapterDeployRequest) => void;
}

/** The panel is memoized behind stable handlers because pages redraw on every prompt keystroke. */
export function DiffusionTrainPanel(props: DiffusionTrainPanelProps) {
  const latest = useRef(props);
  useLayoutEffect(() => {
    latest.current = props;
  });
  const [calls] = useState(() => ({
    onTrainingComplete: () => latest.current.onTrainingComplete?.(),
    onDeploy: (args: AdapterDeployRequest) => latest.current.onDeploy?.(args),
    onDeployVideo: (args: AdapterDeployRequest) => latest.current.onDeployVideo?.(args),
  }));
  return (
    <TrainPanel
      {...props}
      onTrainingComplete={props.onTrainingComplete && calls.onTrainingComplete}
      onDeploy={props.onDeploy && calls.onDeploy}
      onDeployVideo={props.onDeployVideo && calls.onDeployVideo}
    />
  );
}

const TrainPanel = memo(function TrainPanel({
  active,
  page = "image",
  loadedFamily,
  loadedBaseRepo,
  onTrainingComplete,
  onDeploy,
  onDeployVideo,
  familyName,
  onFamilyNameChange,
  baseChoice,
  onBaseChoiceChange,
  onFamiliesChange,
  modelPicked = false,
  savedPresets = false,
}: DiffusionTrainPanelProps) {
  const t = useT();
  const [info, setInfo] = useState<DiffusionTrainingInfo | null>(null);
  const [infoLoadState, setInfoLoadState] = useState<
    "idle" | "loading" | "loaded" | "failed"
  >("idle");
  const reported = Boolean(info?.families?.length);
  const families = useMemo(
    () => (page === "video" && !reported ? VIDEO_PRESETS : mergeFamilies(info?.families)),
    [page, reported, info?.families],
  );
  const offered = useMemo(
    () => offeredFamilies(page, families, familyName),
    [page, families, familyName],
  );

  const setFamilyName = onFamilyNameChange;
  const sentFamilies = useRef<FamilyPreset[]>([...offered]);
  useEffect(() => {
    sentFamilies.current = keepSame(sentFamilies.current, [...offered]);
    onFamiliesChange?.(sentFamilies.current);
  }, [offered, onFamiliesChange]);
  const family = useMemo(
    () => offered.find((f) => f.name === familyName) ?? offered[0],
    [offered, familyName],
  );
  useEffect(() => {
    if (page === "video" && reported && family && family.name !== familyName)
      setFamilyName(family.name);
  }, [page, reported, family, familyName, setFamilyName]);
  const reportedFamily = useMemo(
    () => info?.families?.find((f) => f.name === familyName),
    [info?.families, familyName],
  );
  const isDiT = familyName !== "sdxl";
  const isH3 = trainsOnClips(familyName);
  const things = isH3 ? "clips" : "images";
  // MiniMax-H3-Image trains on 6 distilled sampler steps: no shift or CFG dropout.
  const isH3Image = familyName === "minimax-h3-image";
  const supportsCfgDropout = isDiT && !isH3 && !isH3Image;
  // H3 applies a shift number to video only, so it gets no shared control.
  const supportsFlowShift = isDiT && !isH3 && !isH3Image;
  // An EMPTY precision_modes list on a DiT family means this host cannot train it at all (the reason rides in
  // vram_note); only an ABSENT field means an older backend. SDXL reports [] too but is not precision-gated,
  // hence the isDiT scope.
  const familyUntrainable =
    isDiT &&
    reportedFamily?.precision_modes != null &&
    reportedFamily.precision_modes.length === 0;
  const precisionModes = useMemo<
    Array<"nf4" | "bf16" | "int8" | "fp8" | "mxfp8" | "auto">
  >(() => {
    if (familyUntrainable) return [];
    const reported = reportedFamily?.precision_modes?.filter(
      (m): m is "nf4" | "bf16" | "int8" | "fp8" | "mxfp8" =>
        m === "nf4" || m === "bf16" || m === "int8" || m === "fp8" || m === "mxfp8",
    );
    if (reported && reported.length > 0) return ["auto", ...reported];
    // mxfp8 needs a Blackwell probe, so it is left out of the fallback.
    return ["auto", "nf4", "bf16", "int8", "fp8"];
  }, [reportedFamily?.precision_modes, familyUntrainable]);
  const supportsCompile = reportedFamily?.supports_compile ?? isDiT;
  const system = useSystemInfo();
  // MiniMax-H3 rejects nonzero save_steps.
  const supportsCheckpoints = reportedFamily?.supports_checkpoints ?? true;
  // Video families REFUSE a nonzero sample_every.
  const supportsSamples = reportedFamily?.supports_samples ?? false;
  const supportsBucketing = reportedFamily?.supports_bucketing ?? false;
  // MiniMax-H3 REFUSES a batch above 1, so hide the field when the family caps it at 1.
  const maxBatchSize = reportedFamily?.max_train_batch_size ?? null;
  const batchIsFixed = maxBatchSize != null && maxBatchSize <= 1;

  const setBaseChoice = onBaseChoiceChange;
  const [customBase, setCustomBase] = useState("");

  const [dataset, setDataset] = useState<string>(UPLOAD_DATASET);
  const [uploadName, setUploadName] = useState("my-images");
  const [continuationDatasetName, setContinuationDatasetName] = useState<string | null>(null);
  const uploadNameEdited = useRef(false);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const addInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const folderTarget = useRef("");
  const folderCreatesDataset = useRef(false);
  const [dropActive, setDropActive] = useState(false);
  // Authoritative in-flight guard: `uploading` state reads stale in closures.
  const uploadInFlight = useRef(false);
  const [gridOpen, setGridOpen] = useState(false);
  const [gridRefresh, setGridRefresh] = useState(0);
  const [examples, setExamples] = useState<DiffusionDatasetExample[]>([]);
  const [importingId, setImportingId] = useState<string | null>(null);

  const [outputDir, setOutputDir] = useState("");
  const [instancePrompt, setInstancePrompt] = useState("");

  const [steps, setSteps] = useState(500);
  const [durationUnit, setDurationUnit] = useState<"steps" | "epochs">("steps");
  const [epochs, setEpochs] = useState(10);
  const [learningRate, setLearningRate] = useState(family?.defaults.lr ?? 0.0001);
  const [rank, setRank] = useState(family?.defaults.rank ?? 16);
  const [resolution, setResolution] = useState(family?.defaults.resolution ?? 768);
  const [batchSize, setBatchSize] = useState(1);
  const effectiveBatchSize = maxBatchSize == null ? batchSize : Math.min(batchSize, maxBatchSize);
  const [gradAccum, setGradAccum] = useState(1);
  const [seed, setSeed] = useState(42);
  const [saveSteps, setSaveSteps] = useState(0);
  const [sampleEvery, setSampleEvery] = useState(0);
  const [samplePromptsText, setSamplePromptsText] = useState("");
  // 0 keeps every checkpoint.
  const [saveTotalLimit, setSaveTotalLimit] = useState(2);
  const [lrScheduler, setLrScheduler] = useState<LrScheduler>("constant");
  const [lrWarmupSteps, setLrWarmupSteps] = useState(0);
  const [gradCheckpoint, setGradCheckpoint] = useState(true);
  const [bucketing, setBucketing] = useState(true);
  const [randomFlip, setRandomFlip] = useState(false);
  const [cfgDropout, setCfgDropout] = useState(0);
  const [loraDropout, setLoraDropout] = useState(0);
  // "default" sends nothing, so each family keeps its own default.
  const [flowShiftMode, setFlowShiftMode] = useState<"default" | "custom">("default");
  const [flowShift, setFlowShift] = useState(3);
  const [precision, setPrecision] = useState<"bf16" | "fp16" | "no">("bf16");
  const [basePrecision, setBasePrecision] = useState<
    "nf4" | "bf16" | "int8" | "fp8" | "mxfp8" | "auto"
  >("auto");
  const [compileTransformer, setCompileTransformer] = useState<"off" | "on" | "auto">(
    "auto",
  );
  const [blockSwapMode, setBlockSwapMode] = useState<DiffusionBlockSwapMode>("off");
  const [blockSwapCount, setBlockSwapCount] = useState(8);
  const blockSwapApplies = diffusionBlockSwapApplies({
    supportsBlockSwap: reportedFamily?.supports_block_swap,
    basePrecision,
    gradientCheckpointing: gradCheckpoint,
    system,
  });
  const settingsDirty = useRef(false);
  // Tracked separately: warmup is hidden under "constant", so a stale value is invisible.
  const lrScheduleDirty = useRef(false);
  const precisionDirty = useRef(false);
  // `family` is a new object after every refreshInfo(), so track the base pick by name.
  const baseDirty = useRef(false);
  // Set only by the user's family or base pick; until then a finished run's status may seed the form.
  const modelPickedByUser = useRef(false);
  useEffect(() => {
    if (modelPicked) modelPickedByUser.current = true;
  }, [modelPicked]);
  const seededBaseFamily = useRef<string | null>(null);

  const [starting, setStarting] = useState(false);
  const { status, poll } = useDiffusionTrainingStatus(active);
  const [prevRuns, setPrevRuns] = useState<DiffusionTrainingRunSummary[]>([]);
  const [viewRun, setViewRun] = useState<DiffusionTrainingRunDetail | null>(null);
  const [stopDialogOpen, setStopDialogOpen] = useState(false);
  const [stopRequestedLocal, setStopRequestedLocal] = useState(false);
  const [resumingJobId, setResumingJobId] = useState<string | null>(null);

  // Only the newest request may set state.
  const infoRequestId = useRef(0);
  const refreshInfo = useCallback(async (): Promise<DiffusionTrainingInfo | null> => {
    const requestId = ++infoRequestId.current;
    setInfoLoadState("loading");
    try {
      const i = await getDiffusionTrainingInfo();
      if (requestId === infoRequestId.current) {
        setInfo(i);
        setInfoLoadState("loaded");
      }
      return i;
    } catch {
      if (requestId === infoRequestId.current) setInfoLoadState("failed");
      return null;
    }
  }, []);

  const [wasActive, setWasActive] = useState(false);
  if (active !== wasActive) {
    setWasActive(active);
    if (active) setInfoLoadState("loading");
  }

  // On first activation, load the dataset list and preselect a trainable base.
  const preselected = useRef(false);
  useEffect(() => {
    if (!active) return;
    void refreshInfo().then((i) => {
      if (!i) return;
      const first = !preselected.current;
      preselected.current = true;
      setDataset((cur) => {
        if (cur === UPLOAD_DATASET ? !first : i.datasets.some((d) => d.name === cur)) return cur;
        return i.datasets[0]?.name ?? UPLOAD_DATASET;
      });
    });
  }, [active, refreshInfo]);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    listDiffusionDatasetExamples()
      .then((list) => {
        if (!cancelled) setExamples((prev) => keepSame(prev, list));
      })
      .catch(() => {
        if (!cancelled) setExamples([]);
      });
    return () => {
      cancelled = true;
    };
  }, [active]);

  // An example imports into a folder named after its id.
  const importedNames = useMemo(
    () => new Set((info?.datasets ?? []).map((d) => d.name)),
    [info?.datasets],
  );
  const pendingExamples = useMemo(
    () => (isH3 ? [] : examples.filter((ex) => !importedNames.has(ex.id))),
    [examples, importedNames, isH3],
  );

  const importExample = useCallback(
    async (ex: DiffusionDatasetExample) => {
      setImportingId(ex.id);
      try {
        const res = await runExampleImport(ex);
        await refreshInfo();
        setDataset(res.name);
        setGridOpen(false);
        setGridRefresh((k) => k + 1);
        if (ex.suggested_trigger && res.caption_count === 0 && !instancePrompt.trim()) {
          setInstancePrompt(ex.suggested_trigger);
        }
      } catch (e) {
        toast.error(e instanceof Error ? e.message : "Import failed");
      } finally {
        setImportingId(null);
      }
    },
    [refreshInfo, instancePrompt],
  );

  const seededFromLoaded = useRef(false);
  useEffect(() => {
    if (seededFromLoaded.current || modelPickedByUser.current) return;
    if (!loadedFamily) return;
    if (families.some((f) => f.name === loadedFamily)) {
      setFamilyName(loadedFamily);
      seededFromLoaded.current = true;
    }
  }, [loadedFamily, families]);

  // A restored preset can name a family only /info reports; seeding the fallback would drop its base.
  const familyPending =
    family?.name !== familyName && (infoLoadState === "idle" || infoLoadState === "loading");
  useEffect(() => {
    if (!family || familyPending) return;
    if (seededBaseFamily.current !== family.name) {
      seededBaseFamily.current = family.name;
      baseDirty.current = false;
    }
    // A loaded distilled checkpoint is never in base_repos, so prefer its paired training base.
    const pairedTrainingBase = loadedBaseRepo
      ? resolveDiffusionTrainingBase(reportedFamily, loadedBaseRepo)
      : null;
    const preferLoaded = family.base_repos.includes(baseChoice)
      ? baseChoice
      : loadedBaseRepo && family.base_repos.includes(loadedBaseRepo)
        ? loadedBaseRepo
        : (pairedTrainingBase ?? family.base_repos[0] ?? CUSTOM_BASE);
    if (!baseDirty.current) setBaseChoice(preferLoaded);
    if (!settingsDirty.current) {
      setLearningRate(family.defaults.lr);
      setRank(family.defaults.rank);
      setResolution(family.defaults.resolution);
      setSteps(family.defaults.steps ?? 500);
    }
    // Reset with the family, or a DiT's warmup leaks into SDXL.
    if (!lrScheduleDirty.current) {
      setLrScheduler(family.defaults.lrScheduler ?? "constant");
      setLrWarmupSteps(family.defaults.lrWarmupSteps ?? 0);
    }
    if (!precisionDirty.current) {
      const rec = reportedFamily?.recommended_precision;
      setBasePrecision(
        rec === "nf4" || rec === "bf16" || rec === "int8" || rec === "fp8"
          ? rec
          : "auto",
      );
    }
  }, [family, familyPending, loadedBaseRepo, reportedFamily]);

  // Reset to bf16 on a DiT family, or an fp16 left from SDXL is rejected.
  useEffect(() => {
    if (isDiT) setPrecision("bf16");
  }, [isDiT]);

  // baseChoice can briefly hold another family's repo.
  const effectiveBase =
    baseChoice === CUSTOM_BASE || (family?.base_repos ?? []).includes(baseChoice)
      ? baseChoice
      : family?.base_repos[0] ?? CUSTOM_BASE;

  const resolvedBase = (effectiveBase === CUSTOM_BASE ? customBase : effectiveBase).trim();
  const basePrequantized = isDiT && repoIsPrequantized(resolvedBase);

  // The backend rejects dense precisions on a prequantized base.
  useEffect(() => {
    if (basePrequantized && DENSE_PRECISIONS.has(basePrecision)) {
      precisionDirty.current = false;
      setBasePrecision("auto");
    }
  }, [basePrequantized, basePrecision]);

  const recommendedBasePrecision = reportedFamily?.recommended_precision;
  const defaultPresetParams = useMemo<TrainingPresetParams>(
    () => ({
      familyName,
      baseChoice: effectiveBase,
      customBase,
      durationUnit: "steps",
      steps: family?.defaults.steps ?? 500,
      epochs: 10,
      learningRate: family?.defaults.lr ?? 0.0001,
      rank: family?.defaults.rank ?? 16,
      resolution: family?.defaults.resolution ?? 768,
      batchSize: 1,
      gradAccum: 1,
      seed: 42,
      saveSteps: 0,
      sampleEvery: 0,
      saveTotalLimit: 2,
      lrScheduler: family?.defaults.lrScheduler ?? "constant",
      lrWarmupSteps: family?.defaults.lrWarmupSteps ?? 0,
      gradCheckpoint: true,
      bucketing: true,
      randomFlip: false,
      cfgDropout: 0,
      loraDropout: 0,
      flowShiftMode: "default",
      flowShift: 3,
      precision: "bf16",
      basePrecision:
        recommendedBasePrecision === "nf4" ||
        recommendedBasePrecision === "bf16" ||
        recommendedBasePrecision === "int8" ||
        recommendedBasePrecision === "fp8"
          ? recommendedBasePrecision
          : "auto",
      compileTransformer: "auto",
    }),
    [familyName, effectiveBase, customBase, family, recommendedBasePrecision],
  );
  const currentPresetParams = useMemo<TrainingPresetParams>(
    () => ({
      familyName,
      baseChoice: effectiveBase,
      customBase,
      durationUnit,
      steps,
      epochs,
      learningRate,
      rank,
      resolution,
      batchSize,
      gradAccum,
      seed,
      saveSteps,
      sampleEvery,
      saveTotalLimit,
      lrScheduler,
      lrWarmupSteps,
      gradCheckpoint,
      bucketing,
      randomFlip,
      cfgDropout,
      loraDropout,
      flowShiftMode,
      flowShift,
      precision,
      basePrecision,
      compileTransformer,
    }),
    [
      familyName,
      effectiveBase,
      customBase,
      durationUnit,
      steps,
      epochs,
      learningRate,
      rank,
      resolution,
      batchSize,
      gradAccum,
      seed,
      saveSteps,
      sampleEvery,
      saveTotalLimit,
      lrScheduler,
      lrWarmupSteps,
      gradCheckpoint,
      bucketing,
      randomFlip,
      cfgDropout,
      loraDropout,
      flowShiftMode,
      flowShift,
      precision,
      basePrecision,
      compileTransformer,
    ],
  );
  const presetsReadyRef = useRef(false);
  // Seed from a finished run only after the stored preset applies, else applyPresetParams sees a user edit.
  const [presetsSettled, setPresetsSettled] = useState(!savedPresets);
  const markPresetsSettled = useCallback(() => setPresetsSettled(true), []);
  // Not every control sets a dirty ref, so any edit before presets settle counts.
  const editedBeforePresets = useRef(false);
  const trainRailRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Native listener: the scroller's opening tag must carry only className (rail clamp).
    const root = trainRailRef.current?.parentElement;
    if (!root) {
      return;
    }
    const noteFormEdit = (event: Event) => {
      if (presetsReadyRef.current || !(event.target instanceof Element)) {
        return;
      }
      const control = event.target.closest(
        "input, textarea, button, [role=combobox], [role=switch], [role=radio]",
      );
      if (control && !control.closest("[data-testid=training-generation-presets]")) {
        editedBeforePresets.current = true;
      }
    };
    root.addEventListener("pointerdown", noteFormEdit, true);
    root.addEventListener("keydown", noteFormEdit, true);
    return () => {
      root.removeEventListener("pointerdown", noteFormEdit, true);
      root.removeEventListener("keydown", noteFormEdit, true);
    };
  }, []);
  const applyPresetParams = useCallback(
    (params: TrainingPresetParams) => {
      const userEdited =
        editedBeforePresets.current ||
        settingsDirty.current ||
        lrScheduleDirty.current ||
        precisionDirty.current ||
        baseDirty.current;
      // The stored preset can land seconds after mount; fields edited by then are newer.
      if (!presetsReadyRef.current && userEdited) {
        return params;
      }
      // Default re-seeds from the family; a named preset owns every field.
      const owned = params !== defaultPresetParams;
      settingsDirty.current = owned;
      lrScheduleDirty.current = owned;
      precisionDirty.current = owned;
      if (owned) {
        // Nothing may replace the preset's base: its hyperparameters were chosen for that model.
        modelPickedByUser.current = true;
        seededFromLoaded.current = true;
        seededBaseFamily.current = params.familyName;
        baseDirty.current = true;
      }
      setFamilyName(params.familyName);
      setBaseChoice(params.baseChoice);
      setCustomBase(params.customBase);
      setDurationUnit(params.durationUnit);
      setSteps(params.steps);
      setEpochs(params.epochs);
      setLearningRate(params.learningRate);
      setRank(params.rank);
      setResolution(params.resolution);
      setBatchSize(params.batchSize);
      setGradAccum(params.gradAccum);
      setSeed(params.seed);
      setSaveSteps(params.saveSteps);
      setSampleEvery(params.sampleEvery);
      setSaveTotalLimit(params.saveTotalLimit);
      setLrScheduler(params.lrScheduler);
      setLrWarmupSteps(params.lrWarmupSteps);
      setGradCheckpoint(params.gradCheckpoint);
      setBucketing(params.bucketing);
      setRandomFlip(params.randomFlip);
      setCfgDropout(params.cfgDropout);
      setLoraDropout(params.loraDropout);
      setFlowShiftMode(params.flowShiftMode);
      setFlowShift(params.flowShift);
      setPrecision(params.precision);
      setBasePrecision(params.basePrecision);
      setCompileTransformer(params.compileTransformer);
      return params;
    },
    [defaultPresetParams, setFamilyName, setBaseChoice],
  );

  const applyRunSelection = useCallback(
    (run: { familyName: string; baseModel: string | null }) => {
      seededFromLoaded.current = true;
      seededBaseFamily.current = run.familyName;
      setFamilyName(run.familyName);
      if (run.baseModel) {
        baseDirty.current = true;
        const known = families.find((f) => f.name === run.familyName)?.base_repos.includes(run.baseModel);
        setBaseChoice(known ? run.baseModel : CUSTOM_BASE);
        if (!known) setCustomBase(run.baseModel);
      }
    },
    [families, setFamilyName, setBaseChoice],
  );

  const seededRunJob = useRef<string | null>(null);
  useEffect(() => {
    const jobKey = status?.job_id ?? "";
    if (seededRunJob.current === jobKey) return;
    const run = runningTrainingSelection(status, families, {
      formUntouched: presetsSettled && !modelPickedByUser.current,
    });
    if (!run) return;
    const video = families.find((f) => f.name === run.familyName)?.is_video === true;
    if (page === "video" && !video && !status?.active && status?.status !== "running") return;
    seededRunJob.current = jobKey;
    applyRunSelection(run);
  }, [status, families, page, applyRunSelection, presetsSettled]);

  // The backend keeps the terminal status until the next start, so dismissal is local.
  const [dismissedJobId, setDismissedJobId] = useState<string | null>(null);
  const running = Boolean(status?.active) || status?.status === "running";
  const completed =
    status?.status === "completed" && status.job_id !== dismissedJobId;
  const stoppedWithAdapter =
    status?.status === "stopped" &&
    Boolean(status?.lora_path) &&
    status.job_id !== dismissedJobId;
  const runProgress = diffusionTrainingProgress(status);
  const blockSwapSummary = diffusionBlockSwapSummary(status?.block_swap);

  const stopRequested = running && stopRequestedLocal;

  const liveRunSummary = useMemo(
    () => prevRuns.find((r) => r.job_id === status?.job_id) ?? null,
    [prevRuns, status?.job_id],
  );

  // Must cover every terminal status, or "Train another" traps the run view.
  const terminalStatuses = ["completed", "stopped", "error"];
  const hasRun = Boolean(
    status &&
      status.status !== "idle" &&
      !(terminalStatuses.includes(status.status) && status.job_id === dismissedJobId),
  );

  // Re-armed in onStart too, so a run notifies even if "running" is never observed.
  const notifiedComplete = useRef(false);
  // Keyed by job too: a hidden tab skips idle polls, so another run may finish unseen.
  const notifiedJobId = useRef<string | null>(null);
  useEffect(() => {
    const producedAdapter =
      status?.status === "completed" ||
      (status?.status === "stopped" && Boolean(status?.lora_path));
    const jobId = status?.job_id ?? null;
    if (producedAdapter && (!notifiedComplete.current || notifiedJobId.current !== jobId)) {
      notifiedComplete.current = true;
      notifiedJobId.current = jobId;
      onTrainingComplete?.();
    } else if (status?.status === "running" && notifiedComplete.current) {
      notifiedComplete.current = false;
    }
  }, [status?.status, status?.lora_path, status?.job_id, onTrainingComplete]);

  const selectedDataset =
    dataset !== UPLOAD_DATASET ? info?.datasets.find((d) => d.name === dataset) : undefined;
  const uploadMode = dataset === UPLOAD_DATASET || (info !== null && !selectedDataset);
  const namesLoading =
    uploadMode && (infoLoadState === "idle" || infoLoadState === "loading");
  const namesUnavailable = uploadMode && infoLoadState === "failed";
  const occupiedDatasets = useMemo(() => datasetNamesForCreation(info), [info]);
  const continuingUploadName = isDatasetContinuation(uploadName, continuationDatasetName);
  const createsDataset = uploadMode && !continuingUploadName;
  const takenName = createsDataset ? existingDatasetName(uploadName, occupiedDatasets) : null;
  // Captions-only folders are unlisted; only backend-marked ones are safe (others may be Studio internal).
  const takenNameUnlisted =
    takenName !== null && (info?.continuation_dataset_names ?? []).includes(takenName);
  const takenNameMessage = takenNameUnlisted
    ? `A folder named "${takenName}" already exists but holds no images or clips yet, so it is not in the list. Add to it, or choose another name.`
    : `A set named "${takenName}" already exists. Pick it in the list above to add to it, or choose another name.`;
  useEffect(() => {
    if (!uploadMode || continuingUploadName || uploadNameEdited.current) return;
    setUploadName((current) =>
      existingDatasetName(current, occupiedDatasets) || !current.startsWith(`my-${things}`)
        ? freeDatasetName(occupiedDatasets, things)
        : current,
    );
  }, [uploadMode, continuingUploadName, occupiedDatasets, things]);
  // caption_count covers images and clips, so compare it with this, not image_count.
  const selectedItemCount = selectedDataset ? datasetItemCount(selectedDataset) : 0;
  const fullyCaptioned = Boolean(
    selectedDataset &&
      selectedItemCount > 0 &&
      selectedDataset.caption_count >= selectedItemCount,
  );

  const lossHistory: TrainingSeriesPoint[] = useMemo(() => {
    const h = status?.metric_history;
    if (!h) return [];
    return h.steps.map((step, i) => ({ step, value: h.loss[i] })).filter((p) => p.value != null);
  }, [status?.metric_history]);
  const gradNormHistory: TrainingSeriesPoint[] = useMemo(() => {
    const h = status?.metric_history;
    if (!h?.grad_norm) return [];
    return h.steps
      .map((step, i) => ({ step, value: h.grad_norm?.[i] ?? null }))
      .filter((p): p is TrainingSeriesPoint => p.value != null);
  }, [status?.metric_history]);

  useEffect(() => {
    if (!active) return;
    if (status?.status === "running") return;
    let cancelled = false;
    const refetch = () => {
      listDiffusionTrainingRuns()
        .then((r) => {
          if (!cancelled) setPrevRuns((prev) => keepSame(prev, r.runs));
        })
        .catch(() => {});
    };
    refetch();
    // Terminal status can precede the run JSON being written, so refetch shortly after.
    let delayed: ReturnType<typeof setTimeout> | undefined;
    if (status?.status === "completed" || status?.status === "stopped" || status?.status === "error") {
      delayed = setTimeout(refetch, 1500);
    }
    return () => {
      cancelled = true;
      if (delayed !== undefined) clearTimeout(delayed);
    };
  }, [active, status?.status, status?.job_id]);

  const openPrevRun = useCallback(async (jobId: string) => {
    try {
      const detail = await getDiffusionTrainingRun(jobId);
      setViewRun(detail);
      if (!modelPickedByUser.current) {
        const opened = trainingRunSelection(detail, families);
        if (opened) applyRunSelection(opened);
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Could not load that run");
    }
  }, [families, applyRunSelection]);

  const viewLossHistory: TrainingSeriesPoint[] = useMemo(() => {
    const h = viewRun?.metric_history;
    if (!h) return [];
    return h.steps.map((step, i) => ({ step, value: h.loss[i] })).filter((p) => p.value != null);
  }, [viewRun?.metric_history]);
  const viewGradNormHistory: TrainingSeriesPoint[] = useMemo(() => {
    const h = viewRun?.metric_history;
    if (!h?.grad_norm) return [];
    return h.steps
      .map((step, i) => ({ step, value: h.grad_norm?.[i] ?? null }))
      .filter((p): p is TrainingSeriesPoint => p.value != null);
  }, [viewRun?.metric_history]);

  const [replaceAsk, setReplaceAsk] = useState<{
    names: string[];
    captions: string[];
    dataset: string;
    canKeep: boolean;
    answer: (choice: "replace" | "keep" | null) => void;
  } | null>(null);
  const asked = (replaceAsk?.names.length ?? 0) + (replaceAsk?.captions.length ?? 0);
  const uploadTo = useCallback(
    async (name: string, picked: File[], createOnly = false) => {
      if (picked.length === 0) return;
      if (!name) {
        toast.error("Give the dataset a folder name, e.g. my-style-photos.");
        return;
      }
      const { files: selected, skipped, collisions } = selectDatasetFiles(picked);
      if (collisions.length > 0) {
        const { kind, first, second } = collisions[0];
        const more =
          collisions.length > 1
            ? ` ${collisions.length - 1} other pair${collisions.length === 2 ? "" : "s"} clash too.`
            : "";
        toast.error(
          (kind === "name"
            ? `"${first}" and "${second}" have the same file name, and a dataset folder is ` +
              "flat, so one would overwrite the other."
            : `"${first}" and "${second}" differ only by extension, so they would share one ` +
              "caption file.") + `${more} Rename them and upload again.`,
        );
        return;
      }
      if (selected.length === 0) {
        toast.error(
          `Nothing to upload. Pick images (${DATASET_IMAGE_EXTS.join(", ")}) or ` +
            `clips (${DATASET_CLIP_EXTS.join(", ")}) and, ` +
            "optionally, a caption file beside each one.",
        );
        return;
      }
      if (uploadInFlight.current) {
        toast.error("An upload is already running. Wait for it to finish, then try again.");
        return;
      }
      uploadInFlight.current = true;
      setUploading(true);
      try {
        const { files: fitted, resized } = await fitDatasetPhotos(selected);
        let files = fitted;
        const misKeyed = await metadataKeyedOnSubfolders(files);
        let maxBytes: number;
        try {
          maxBytes = (await loadUploadLimitSettings({ force: true })).maxUploadSizeBytes;
        } catch (e) {
          toast.error(
            "Could not read the upload size limit, so nothing was uploaded: " +
              `${e instanceof Error ? e.message : "the limit could not be read"}. Try again.`,
          );
          return;
        }
        let chunks = chunkDatasetUpload(files, maxBytes);
        // Refuse up front: earlier slices would already be committed before the 413.
        const over = oversizedChunk(chunks, maxBytes);
        if (over) {
          toast.error(
            `"${over}" is over the ${getCachedUploadLimitLabel()} upload limit, so nothing was ` +
              "uploaded. Raise the limit in Settings, or leave that file out.",
          );
          return;
        }
        const known = await refreshInfo();
        if (!known) {
          toast.error(
            "Could not read the dataset list, so nothing was uploaded. Try again.",
          );
          return;
        }
        // A case-insensitive dataset root maps "photos" onto "Photos".
        const folders = [
          ...known.datasets,
          ...(known.continuation_dataset_names ?? []).map((name) => ({ name })),
        ];
        const folder =
          folders.find((d) => d.name === name) ??
          folders.find((d) => d.name.toLowerCase() === name.toLowerCase());
        let replaceCaptions = false;
        if (folder) {
          let listing: Awaited<ReturnType<typeof listDiffusionDatasetImages>>;
          try {
            listing = await listDiffusionDatasetImages(folder.name);
          } catch (e) {
            toast.error(
              `Could not read what "${folder.name}" already holds, so nothing was uploaded: ` +
                `${e instanceof Error ? e.message : "the dataset could not be listed"}. Try again.`,
            );
            return;
          }
          const held = listing.images.map((i) => i.filename);
          const clash = existingStemClash(files, held);
          if (clash) {
            toast.error(
              `"${clash.second}" and "${clash.first}", already in "${folder.name}", differ only by ` +
                "extension, so they would share one caption file. Nothing was uploaded; " +
                "rename it and try again.",
            );
            return;
          }
          const foldCase = ["mac", "windows"].includes(usePlatformStore.getState().deviceType);
          const replaced = replacedItems(files, held, foldCase);
          const captions = await replacedCaptions(files, listing, foldCase);
          if (replaced.length + captions.length > 0) {
            const kept = await keepingCaptions(files, captions, listing, foldCase);
            const choice = await new Promise<"replace" | "keep" | null>((answer) =>
              setReplaceAsk({
                names: replaced,
                captions: captions.map(destinationName),
                dataset: folder.name,
                canKeep: captions.length > 0 && kept.length > 0,
                answer,
              }),
            );
            setReplaceAsk(null);
            if (!choice) return;
            replaceCaptions = choice === "replace";
            if (choice === "keep") {
              files = kept;
              chunks = chunkDatasetUpload(files, maxBytes);
            }
          }
        }
        let res = await uploadDiffusionDataset(name, chunks[0], createOnly, replaceCaptions);
        let sent = res.uploaded;
        let stopped: string | null = null;
        for (const chunk of chunks.slice(1)) {
          try {
            res = await uploadDiffusionDataset(name, chunk, false, replaceCaptions);
            sent += res.uploaded;
          } catch (e) {
            stopped = e instanceof Error ? e.message : "upload failed";
            break;
          }
        }
        if (stopped) {
          toast.error(
            `Uploaded ${sent} of ${files.length} files into "${res.name}", then stopped: ` +
              `${stopped}`,
          );
        } else {
          toast.success(
            `Uploaded ${sent} file${sent === 1 ? "" : "s"} - ` +
              `"${res.name}" now has ${datasetItemLabel(res)}, ` +
              `${res.caption_count} captioned`,
          );
        }
        if (resized > 0) {
          toast.info(
            `${resized} photo${resized === 1 ? " was" : "s were"} larger than ${MAX_UPLOAD_IMAGE_SIDE} px, so ` +
              `${resized === 1 ? "a smaller copy was" : "smaller copies were"} uploaded.`,
          );
        }
        if (skipped > 0) {
          toast.info(
            `Skipped ${skipped} file${skipped === 1 ? "" : "s"} that ` +
              `${skipped === 1 ? "was" : "were"} neither an image, a clip, nor a caption.`,
          );
        }
        const resultCaptionsOnly = res.image_count === 0 && (res.clip_count ?? 0) === 0;
        if (resultCaptionsOnly) {
          setContinuationDatasetName(res.name);
          toast.info(
            `"${res.name}" holds captions but no images or clips yet, so it stays out of the ` +
              "dataset picker until you add some.",
          );
        } else {
          setContinuationDatasetName(null);
        }
        if (misKeyed) {
          toast.info(
            `${misKeyed} keys its captions on subfolder paths, and a dataset folder is flat, ` +
              "so those rows will not match. A .txt beside each file always will.",
          );
        }
        await refreshInfo();
        setDataset(res.name);
        setGridRefresh((k) => k + 1);
      } catch (e) {
        toast.error(e instanceof Error ? e.message : "Upload failed");
      } finally {
        uploadInFlight.current = false;
        setUploading(false);
      }
    },
    [refreshInfo],
  );

  const pickFolder = useCallback((name: string, createOnly = false) => {
    folderTarget.current = name;
    folderCreatesDataset.current = createOnly;
    folderInputRef.current?.click();
  }, []);

  const dropTarget = uploadMode ? uploadName.trim() : dataset;
  const onDrop = useCallback(
    async (event: DragEvent) => {
      if (isTauri) return;
      // preventDefault on a text drag would break editing in the caption boxes.
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      setDropActive(false);
      if (namesLoading) {
        toast.error("Your image sets are still loading. Drop again in a moment.");
        return;
      }
      if (namesUnavailable) {
        toast.error("Could not load your image sets. Retry before dropping files.");
        return;
      }
      if (takenName) {
        toast.error(takenNameMessage);
        return;
      }
      if (uploadInFlight.current) {
        toast.error("An upload is already running. Wait for it to finish, then drop again.");
        return;
      }
      let dropped: File[];
      uploadInFlight.current = true;
      setUploading(true);
      try {
        dropped = await filesFromDataTransfer(event.dataTransfer);
      } catch {
        toast.error(
          "Could not read every file in that folder, so nothing was uploaded. Try the folder " +
            "button instead.",
        );
        return;
      } finally {
        // uploadTo re-takes it synchronously, so no await sits in the gap.
        uploadInFlight.current = false;
        setUploading(false);
      }
      if (dropped.length === 0) {
        toast.error("That drop had no files in it.");
        return;
      }
      await uploadTo(dropTarget, dropped, createsDataset);
    },
    [
      dropTarget,
      uploadTo,
      createsDataset,
      namesLoading,
      namesUnavailable,
      takenName,
      takenNameMessage,
    ],
  );

  const onStart = useCallback(async () => {
    const baseModel = (effectiveBase === CUSTOM_BASE ? customBase : effectiveBase).trim();
    if (!baseModel) {
      toast.error("Pick a base model (or fill in the custom repo/path).");
      return;
    }
    if (dataset === UPLOAD_DATASET) {
      toast.error(`Upload your training ${things} first (or pick an existing dataset).`);
      return;
    }
    if (!outputDir.trim()) {
      toast.error("Name the adapter (this becomes its folder under Unsloth outputs).");
      return;
    }
    // The backend silently skips uncaptioned images when instance_prompt is empty.
    if (
      selectedDataset &&
      selectedDataset.caption_count < selectedItemCount &&
      !instancePrompt.trim()
    ) {
      toast.error(
        selectedDataset.caption_count === 0
          ? "This dataset has no captions - add a trigger prompt so the trainer knows " +
              "what to learn (it becomes the caption for every item)."
          : `Only ${selectedDataset.caption_count} of ${selectedItemCount} items ` +
              "have captions - the rest would be silently skipped. Add a trigger prompt " +
              "(it becomes their caption) or caption every one.",
      );
      return;
    }
    if (durationUnit === "epochs") {
      if (epochs < 1) return toast.error("Epochs must be at least 1.");
    } else if (steps < 1) {
      return toast.error("Steps must be at least 1.");
    }
    if (rank < 1) return toast.error("LoRA rank must be at least 1.");
    if (resolution < 64 || resolution % 8 !== 0) {
      return toast.error("Resolution must be a multiple of 8 and at least 64.");
    }
    if (batchSize < 1) return toast.error("Batch size must be at least 1.");
    if (gradAccum < 1) return toast.error("Gradient accumulation must be at least 1.");
    if (learningRate <= 0) return toast.error("Learning rate must be greater than 0.");
    if (lrWarmupSteps < 0) return toast.error("Warmup steps cannot be negative.");
    if (supportsCfgDropout && !(cfgDropout >= 0 && cfgDropout <= 1)) {
      return toast.error("Caption dropout must be between 0 and 1.");
    }
    if (!(loraDropout >= 0 && loraDropout < 1)) {
      return toast.error("LoRA dropout must be at least 0 and below 1.");
    }
    if (supportsFlowShift && flowShiftMode === "custom" && !(flowShift > 0)) {
      return toast.error("Timestep shift must be greater than 0.");
    }
    setStarting(true);
    setStopRequestedLocal(false);
    notifiedComplete.current = false;
    setViewRun(null);
    try {
      await startDiffusionTraining({
        base_model: baseModel,
        model_family: family?.name,
        data_dir: dataset,
        output_dir: outputDir.trim(),
        instance_prompt: fullyCaptioned ? undefined : instancePrompt.trim() || undefined,
        resolution,
        train_steps: durationUnit === "epochs" ? undefined : steps,
        num_epochs: durationUnit === "epochs" ? epochs : undefined,
        learning_rate: learningRate,
        // Hidden fields are not reset, so send the family cap.
        train_batch_size: effectiveBatchSize,
        gradient_accumulation_steps: gradAccum,
        seed,
        gradient_checkpointing: gradCheckpoint,
        bucketing: supportsBucketing ? bucketing : undefined,
        random_flip: randomFlip,
        lr_scheduler: lrScheduler,
        lr_warmup_steps: lrScheduler === "constant" ? 0 : lrWarmupSteps,
        lora_rank: rank,
        // Hidden fields are not reset, so send 0 without checkpoint support.
        save_steps: supportsCheckpoints ? Math.max(0, Math.floor(saveSteps)) : 0,
        sample_every: supportsSamples ? Math.max(0, Math.floor(sampleEvery)) : 0,
        sample_prompts:
          supportsSamples && sampleEvery > 0 ? parseSamplePrompts(samplePromptsText) : [],
        save_total_limit: supportsCheckpoints ? Math.max(0, Math.floor(saveTotalLimit)) : undefined,
        cfg_dropout: supportsCfgDropout ? cfgDropout : undefined,
        lora_dropout: loraDropout,
        flow_shift: supportsFlowShift && flowShiftMode === "custom" ? flowShift : undefined,
        mixed_precision: precision,
        base_precision: isDiT ? basePrecision : undefined,
        compile_transformer: supportsCompile ? compileTransformer : undefined,
        block_swap: diffusionBlockSwapPayload(blockSwapApplies, blockSwapMode, blockSwapCount),
        hf_token: hfApiToken(getHfToken()) || undefined,
      });
      toast.success("Preparing training…");
      void poll();
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Failed to start training");
    } finally {
      setStarting(false);
    }
  }, [
    effectiveBase,
    customBase,
    family,
    dataset,
    selectedDataset,
    selectedItemCount,
    outputDir,
    instancePrompt,
    fullyCaptioned,
    resolution,
    steps,
    durationUnit,
    epochs,
    learningRate,
    batchSize,
    gradAccum,
    seed,
    saveSteps,
    sampleEvery,
    samplePromptsText,
    supportsSamples,
    saveTotalLimit,
    gradCheckpoint,
    supportsBucketing,
    bucketing,
    randomFlip,
    cfgDropout,
    supportsCfgDropout,
    loraDropout,
    flowShiftMode,
    flowShift,
    supportsFlowShift,
    lrScheduler,
    lrWarmupSteps,
    rank,
    precision,
    isDiT,
    basePrecision,
    supportsCompile,
    supportsCheckpoints,
    effectiveBatchSize,
    compileTransformer,
    blockSwapApplies,
    blockSwapMode,
    blockSwapCount,
    poll,
  ]);

  const onResume = useCallback(
    async (jobId: string) => {
      setResumingJobId(jobId);
      try {
        const detail = await getDiffusionTrainingRun(jobId);
        const resumed = trainingRunSelection(detail, families);
        if (resumed) applyRunSelection(resumed);
        const payload = buildDiffusionResumePayload(detail, {
          hfToken: hfApiToken(getHfToken()) || undefined,
        });
        await startDiffusionTraining(payload);
        setStopRequestedLocal(false);
        notifiedComplete.current = false;
        setViewRun(null);
        setDismissedJobId(null);
        toast.success(
          detail.checkpoint_step != null
            ? `Resuming from step ${detail.checkpoint_step}`
            : "Resuming training",
        );
        void poll();
      } catch (e) {
        toast.error(e instanceof Error ? e.message : "Failed to resume training");
      } finally {
        setResumingJobId(null);
      }
    },
    [poll, families, applyRunSelection],
  );

  const onStop = useCallback(
    async (save: boolean) => {
      setStopDialogOpen(false);
      setStopRequestedLocal(true);
      try {
        await stopDiffusionTraining(save);
        toast.success(
          save
            ? "Stop requested; saving the adapter after the current step."
            : "Stop requested; discarding this run after the current step.",
        );
        void poll();
      } catch (e) {
        setStopRequestedLocal(false);
        toast.error(e instanceof Error ? e.message : "Failed to stop training");
      }
    },
    [poll],
  );

  // The images loader refuses video bases.
  const isVideoFamily = useCallback(
    (famName: string) => info?.families?.find((f) => f.name === famName)?.is_video === true,
    [info?.families],
  );
  const canDeployFamily = useCallback(
    (famName: string) => !isVideoFamily(famName) || Boolean(onDeployVideo),
    [isVideoFamily, onDeployVideo],
  );
  const deployLabel = (famName: string) =>
    isVideoFamily(famName) ? t("imageTrain.deployToVideo") : t("imageTrain.deployToCreate");
  const resumeLabel = (run: { checkpoint_step?: number | null }) =>
    run.checkpoint_step != null
      ? t("imageTrain.resumeFromStep", { step: run.checkpoint_step })
      : t("imageTrain.resumeTraining");

  const navigate = useNavigate();
  const exportAdapter = useCallback(
    (catalogPath: string) => void navigate({ to: "/export", search: { imageLora: catalogFileName(catalogPath) } }),
    [navigate],
  );
  const deployRun = useCallback(
    (run: DiffusionDeployRun) => {
      const request = diffusionDeployRequest(info?.families, run);
      if (!request) {
        toast.error("Could not determine the base model to load for this adapter.");
        return;
      }
      (isVideoFamily(request.family) ? onDeployVideo : onDeploy)?.(request);
    },
    [info?.families, isVideoFamily, onDeploy, onDeployVideo],
  );
  const liveDeploy =
    status &&
    liveDeployRun(status, liveRunSummary, {
      baseModel: effectiveBase === CUSTOM_BASE ? customBase : effectiveBase,
      family: family?.name || "",
      trigger: instancePrompt,
    });

  // Editing fields no family seeds must not stop a family switch reseeding rank/LR/resolution.
  const keepFamilyDefaults = () => {};
  const numberField = (
    label: string,
    value: number,
    set: (n: number) => void,
    fallback: number,
    extra?: { min?: number; step?: number; hint?: ReactNode; markDirty?: () => void },
  ) => (
    <div className={fieldClass}>
      <FieldLabel hint={extra?.hint}>{label}</FieldLabel>
      <NumberInput
        min={extra?.min ?? 1}
        step={extra?.step}
        value={value}
        onChange={(e) => {
          if (extra?.markDirty) extra.markDirty();
          else settingsDirty.current = true;
          // A real 0 is legal for Seed and warmup steps.
          const parsed = Number(e.target.value);
          set(Number.isNaN(parsed) ? fallback : parsed);
        }}
        className="h-8 text-xs"
      />
    </div>
  );

  const familyStepGuidance = stepGuidanceText(
    family?.label ?? familyName,
    reportedFamily?.step_guidance,
    selectedItemCount,
    effectiveBatchSize * Math.max(1, gradAccum),
  );
  const durationField = (
    <div className={fieldClass}>
      <FieldLabel hint={t("imageTrain.durationHint")}>
        {durationUnit === "epochs" ? t("imageTrain.epochs") : t("imageTrain.steps")}
      </FieldLabel>
      <div className="flex gap-1.5">
        <NumberInput
          min={1}
          value={durationUnit === "epochs" ? epochs : steps}
          onChange={(e) => {
            settingsDirty.current = true;
            const n = Number(e.target.value) || 1;
            if (durationUnit === "epochs") setEpochs(n);
            else setSteps(n);
          }}
          className="h-8 min-w-0 flex-1 text-xs"
        />
        <Select
          value={durationUnit}
          onValueChange={(v) => {
            settingsDirty.current = true;
            setDurationUnit(v as "steps" | "epochs");
          }}
        >
          <SelectTrigger
            className="h-8 w-24 pr-2.5 text-xs [&_svg]:size-3.5"
            aria-label={t("imageTrain.runLengthUnit")}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="create-menu">
            <SelectItem value="steps">{t("imageTrain.steps")}</SelectItem>
            <SelectItem value="epochs">{t("imageTrain.epochs")}</SelectItem>
          </SelectContent>
        </Select>
      </div>
      {familyStepGuidance ? (
        <p className="text-ui-10 leading-snug text-muted-foreground" data-testid="train-step-guidance">
          {familyStepGuidance}
        </p>
      ) : null}
    </div>
  );

  const precisionLabel = (
    m: "nf4" | "bf16" | "int8" | "fp8" | "mxfp8" | "auto",
  ): string => {
    if (m === "auto") return t("imageTrain.precisionAuto");
    if (m === "nf4") return t("imageTrain.precisionNf4");
    if (m === "bf16") return t("imageTrain.precisionBf16Fastest");
    if (m === "int8") return "int8";
    if (m === "mxfp8") return t("imageTrain.precisionMxfp8");
    return t("imageTrain.precisionFp8Experimental");
  };

  // A cell needs 150px, so 324px fits two columns and 498px three.
  const trainingSettings = (
    <div className="@container flex flex-col gap-6">
      <div className="grid grid-cols-1 gap-x-6 gap-y-5 @min-[324px]:grid-cols-2 @min-[498px]:grid-cols-3">
        {durationField}
        {numberField(t("imageTrain.loraRank"), rank, setRank, 1, {
          hint: t("imageTrain.loraRankHint"),
        })}
        {numberField(t("imageTrain.resolution"), resolution, setResolution, 512, {
          min: 64,
          step: 64,
          hint: t("imageTrain.resolutionHint"),
        })}
        {!batchIsFixed &&
          numberField(t("imageTrain.batch"), batchSize, setBatchSize, 1, {
            hint: t("imageTrain.batchHint"),
          })}
        {numberField(t("imageTrain.gradAccum"), gradAccum, setGradAccum, 1, {
          hint: batchIsFixed
            ? t("imageTrain.gradAccumHintClips")
            : t("imageTrain.gradAccumHint"),
        })}
        {numberField(t("imageTrain.seed"), seed, setSeed, 42, {
          min: 0,
          hint: t("imageTrain.seedHint"),
        })}
        {supportsCheckpoints &&
          numberField(t("imageTrain.checkpointEvery"), saveSteps, setSaveSteps, 0, {
            min: 0,
            hint: t("imageTrain.checkpointEveryHint"),
          })}
        {supportsSamples &&
          numberField(t("imageTrain.sampleEvery"), sampleEvery, setSampleEvery, 0, {
            min: 0,
            hint: t("imageTrain.sampleEveryHint"),
          })}
        {supportsCheckpoints &&
          saveSteps > 0 &&
          numberField(t("imageTrain.keepCheckpoints"), saveTotalLimit, setSaveTotalLimit, 2, {
            min: 0,
            markDirty: keepFamilyDefaults,
            hint: t("imageTrain.keepCheckpointsHint"),
          })}
      </div>

      {supportsSamples && sampleEvery > 0 && (
        <div className={fieldClass}>
          <FieldLabel
            hint={t("imageTrain.samplePromptsHint", { max: MAX_SAMPLE_PROMPTS })}
          >
            {t("imageTrain.samplePrompts")}
          </FieldLabel>
          <Textarea
            value={samplePromptsText}
            aria-label={t("imageTrain.samplePrompts")}
            placeholder={instancePrompt.trim() || t("imageTrain.triggerPlaceholderImage")}
            onChange={(e) => setSamplePromptsText(e.target.value)}
            rows={2}
            className="min-h-0 text-xs"
          />
        </div>
      )}

      <div className="grid grid-cols-1 items-start gap-x-6 gap-y-5 @min-[324px]:grid-cols-2 @min-[498px]:grid-cols-3">
        {numberField(t("imageTrain.learningRate"), learningRate, setLearningRate, 0.0001, {
          min: 0,
          step: 0.00001,
          hint: t("imageTrain.learningRateHint"),
        })}
        <div className={fieldClass}>
          <FieldLabel hint={t("imageTrain.lrScheduleHint")}>
            {t("imageTrain.lrSchedule")}
          </FieldLabel>
          <Select
            value={lrScheduler}
            onValueChange={(v) => {
              lrScheduleDirty.current = true;
              setLrScheduler(v as LrScheduler);
            }}
          >
            <SelectTrigger className={selectClass} aria-label={t("imageTrain.lrSchedule")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="create-menu">
              <SelectItem value="constant">{t("imageTrain.lrConstant")}</SelectItem>
              <SelectItem value="constant_with_warmup">{t("imageTrain.lrConstantWarmup")}</SelectItem>
              <SelectItem value="cosine">{t("imageTrain.lrCosine")}</SelectItem>
              <SelectItem value="linear">{t("imageTrain.lrLinear")}</SelectItem>
            </SelectContent>
          </Select>
        </div>
        {lrScheduler !== "constant" &&
          numberField(t("imageTrain.warmupSteps"), lrWarmupSteps, setLrWarmupSteps, 0, {
            min: 0,
            hint: t("imageTrain.warmupStepsHint"),
            markDirty: () => {
              lrScheduleDirty.current = true;
            },
          })}
      </div>

      <div className="grid grid-cols-1 items-start gap-x-6 gap-y-5 @min-[324px]:grid-cols-2 @min-[498px]:grid-cols-3">
        <div className={fieldClass}>
          <FieldLabel hint={t("imageTrain.gradCheckpointHint")}>
            {t("imageTrain.gradCheckpoint")}
          </FieldLabel>
          <Select
            value={gradCheckpoint ? "on" : "off"}
            onValueChange={(v) => setGradCheckpoint(v === "on")}
          >
            <SelectTrigger className={selectClass} aria-label={t("imageTrain.gradCheckpoint")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="create-menu">
              <SelectItem value="on">{t("imageTrain.gradCheckpointOn")}</SelectItem>
              <SelectItem value="off">{t("imageTrain.gradCheckpointOff")}</SelectItem>
            </SelectContent>
          </Select>
        </div>

        {supportsBucketing && (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.aspectBucketsHint")}>
              {t("imageTrain.aspectBuckets")}
            </FieldLabel>
            <Select
              value={bucketing ? "on" : "off"}
              onValueChange={(v) => setBucketing(v === "on")}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.aspectBuckets")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                <SelectItem value="on">{t("imageTrain.aspectBucketsOn")}</SelectItem>
                <SelectItem value="off">{t("imageTrain.aspectBucketsOff")}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {!isH3 && !isH3Image && (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.randomFlipHint")}>
              {t("imageTrain.randomFlip")}
            </FieldLabel>
            <Select
              value={randomFlip ? "on" : "off"}
              onValueChange={(v) => setRandomFlip(v === "on")}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.randomFlip")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                <SelectItem value="off">{t("imageTrain.off")}</SelectItem>
                <SelectItem value="on">{t("imageTrain.randomFlipOn")}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {supportsCfgDropout &&
          numberField(t("imageTrain.captionDropout"), cfgDropout, setCfgDropout, 0, {
            min: 0,
            markDirty: keepFamilyDefaults,
            step: 0.05,
            hint: t("imageTrain.captionDropoutHint"),
          })}
        {numberField(t("imageTrain.loraDropout"), loraDropout, setLoraDropout, 0, {
          min: 0,
          markDirty: keepFamilyDefaults,
          step: 0.05,
          hint: t("imageTrain.loraDropoutHint"),
        })}
        {supportsFlowShift && (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.timestepShiftHint")}>
              {t("imageTrain.timestepShift")}
            </FieldLabel>
            <Select
              value={flowShiftMode}
              onValueChange={(v) => setFlowShiftMode(v as "default" | "custom")}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.timestepShift")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                <SelectItem value="default">{t("imageTrain.defaultOption")}</SelectItem>
                <SelectItem value="custom">{t("imageTrain.customOption")}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {supportsFlowShift &&
          flowShiftMode === "custom" &&
          numberField(t("imageTrain.shiftValue"), flowShift, setFlowShift, 3, {
            min: 0.1,
            step: 0.5,
            markDirty: keepFamilyDefaults,
            hint: t("imageTrain.shiftValueHint"),
          })}

        {isDiT ? (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.basePrecisionHint")}>
              {t("imageTrain.basePrecision")}
            </FieldLabel>
            <Select
              value={basePrecision}
              onValueChange={(v) => {
                precisionDirty.current = true;
                setBasePrecision(v as typeof basePrecision);
              }}
              disabled={familyUntrainable}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.basePrecision")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                {precisionModes.map((m) => (
                  <SelectItem
                    key={m}
                    value={m}
                    disabled={basePrequantized && DENSE_PRECISIONS.has(m)}
                  >
                    {precisionLabel(m)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {(familyUntrainable || basePrequantized) && (
              <p className="text-ui-11 leading-snug text-muted-foreground">
                {familyUntrainable
                  ? t("imageTrain.gpuCannotTrainFamily")
                  : t("imageTrain.baseAlready4Bit")}
              </p>
            )}
          </div>
        ) : (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.precisionHint")}>
              {t("imageTrain.precision")}
            </FieldLabel>
            <Select
              value={precision}
              onValueChange={(v) => setPrecision(v as "bf16" | "fp16" | "no")}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.precision")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                <SelectItem value="bf16">{t("imageTrain.precisionBf16Default")}</SelectItem>
                <SelectItem value="fp16">{t("imageTrain.precisionFp16Older")}</SelectItem>
                <SelectItem value="no">{t("imageTrain.precisionFp32NoMixed")}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {supportsCompile && (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.compileTransformerHint")}>
              {t("imageTrain.compileTransformer")}
            </FieldLabel>
            <Select
              value={compileTransformer}
              onValueChange={(v) =>
                setCompileTransformer(v as typeof compileTransformer)
              }
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.compileTransformer")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                <SelectItem value="auto">{t("imageTrain.precisionAuto")}</SelectItem>
                <SelectItem value="on">{t("imageTrain.compileOn")}</SelectItem>
                <SelectItem value="off">{t("imageTrain.off")}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {blockSwapApplies && (
          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.blockSwapHint")}>
              {t("imageTrain.blockSwap")}
            </FieldLabel>
            <Select
              value={blockSwapMode}
              onValueChange={(v) => setBlockSwapMode(v as DiffusionBlockSwapMode)}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.blockSwap")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                <SelectItem value="off">{t("imageTrain.off")}</SelectItem>
                <SelectItem value="auto">{t("imageTrain.blockSwapAuto")}</SelectItem>
                <SelectItem value="count">{t("imageTrain.blockSwapCount")}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {blockSwapApplies &&
          blockSwapMode === "count" &&
          numberField(t("imageTrain.blocksToSwap"), blockSwapCount, setBlockSwapCount, 8, {
            min: 1,
            step: 1,
            hint: t("imageTrain.blocksToSwapHint"),
          })}
      </div>
    </div>
  );

  // overflow-x-hidden: an unset overflow-x computes to auto, letting a wide row pan the page on a phone.
  return (
    <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col overflow-y-auto overflow-x-hidden pr-5 sm:pr-8 @[50rem]:flex-row @[50rem]:overflow-hidden">
      <div ref={trainRailRef} className="flex w-full min-w-0 shrink-0 flex-col border-b border-border/60 pl-10 max-sm:pl-5 @[50rem]:w-[min(var(--media-rail-width,calc(336px*var(--ui-space-scale,1))),calc(100%-var(--media-header-min-width,13rem)+--spacing(8)))] @[50rem]:overflow-hidden @[50rem]:border-r @[50rem]:border-b-0">
        <SettingsScroller>
          <div className="mb-1 flex items-start justify-between gap-3">
            <div className="grid min-w-0 gap-1.5">
              <h2 className="flex items-center gap-2 font-heading text-xl font-medium leading-none">
                <HugeiconsIcon
                  icon={TestTubeOutlineIcon}
                  className="size-[calc(18px*var(--ui-space-scale,1))] shrink-0"
                />
                {t("imageTrain.title")}
              </h2>
              <p className="text-xs leading-snug text-muted-foreground">
                {t("imageTrain.subtitle")}{" "}
                <a
                  href={diffusionTrainGuideUrl(familyName, info?.families)}
                  target="_blank"
                  rel="noopener noreferrer"
                  aria-label={t("imageTrain.guideAria")}
                  className="text-primary underline"
                >
                  {t("imageTrain.guide")}
                </a>
              </p>
            </div>
            {savedPresets ? (
              <TrainingPresetControl
                defaultParams={defaultPresetParams}
                currentParams={currentPresetParams}
                applyParams={applyPresetParams}
                readyRef={presetsReadyRef}
                onReady={markPresetsSettled}
              />
            ) : null}
          </div>

          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.modelFamilyHint")}>
              {t("imageTrain.modelFamily")}
            </FieldLabel>
            <Select
              value={familyName}
              onValueChange={(v) => {
                modelPickedByUser.current = true;
                setFamilyName(v);
              }}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.modelFamily")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                {offered.map((f) => (
                  <SelectItem key={f.name} value={f.name}>
                    {f.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <FamilyFacts family={family} baseModel={resolvedBase} />
          </div>

          <div className={fieldClass}>
            <FieldLabel hint={t("imageTrain.baseModelHint")}>
              {t("imageTrain.baseModel")}
            </FieldLabel>
            <Select
              value={effectiveBase}
              onValueChange={(v) => {
                baseDirty.current = true;
                modelPickedByUser.current = true;
                setBaseChoice(v);
              }}
            >
              <SelectTrigger className={selectClass} aria-label={t("imageTrain.baseModel")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                {(family?.base_repos ?? []).map((repo) => (
                  <SelectItem key={repo} value={repo}>
                    {repo}
                  </SelectItem>
                ))}
                <SelectItem value={CUSTOM_BASE}>{t("imageTrain.customBaseOption")}</SelectItem>
              </SelectContent>
            </Select>
            {effectiveBase === CUSTOM_BASE && (
              <Input
                value={customBase}
                aria-label={t("imageTrain.customBaseAria")}
                placeholder={t("imageTrain.customBasePlaceholder")}
                spellCheck={false}
                onChange={(e) => {
                  modelPickedByUser.current = true;
                  setCustomBase(e.target.value);
                }}
                className="h-8 text-xs"
              />
            )}
          </div>

          <div
            data-tour="images-train-dataset"
            className={cn(
              fieldClass,
              "rounded-lg transition-colors",
              dropActive &&
                "outline-2 outline-dashed outline-offset-4 outline-wash-30 dark:outline-wash-60",
            )}
            onDragOver={(e) => {
              // Tauri consumes OS drags before the webview.
              if (isTauri) return;
              if (!e.dataTransfer.types.includes("Files")) return;
              e.preventDefault();
              setDropActive(true);
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                setDropActive(false);
              }
            }}
            onDrop={(e) => void onDrop(e)}
          >
            <FieldLabel
              hint={
                isH3
                  ? t("imageTrain.datasetHintClips")
                  : page === "video"
                    ? t("imageTrain.datasetHintVideoImages")
                    : t("imageTrain.datasetHintImages")
              }
            >
              {isH3 ? t("imageTrain.trainingClips") : t("imageTrain.trainingImages")}
            </FieldLabel>
            <div className="flex items-center gap-2">
              <Select
                value={uploadMode ? UPLOAD_DATASET : dataset}
                onValueChange={(v) => {
                  if (v.startsWith(EXAMPLE_PREFIX)) {
                    const ex = pendingExamples.find((x) => x.id === v.slice(EXAMPLE_PREFIX.length));
                    if (ex) void importExample(ex);
                    return;
                  }
                  // Any explicit pick ends a continuation.
                  setContinuationDatasetName(null);
                  if (v === UPLOAD_DATASET && existingDatasetName(uploadName, occupiedDatasets)) {
                    uploadNameEdited.current = false;
                    setUploadName(freeDatasetName(occupiedDatasets, things));
                  }
                  setDataset(v);
                  setGridOpen(false);
                }}
                disabled={importingId !== null}
              >
                <SelectTrigger className={cn(selectClass, "flex-1")} aria-label={isH3 ? t("imageTrain.trainingClips") : t("imageTrain.trainingImages")}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="create-menu">
                  {(info?.datasets ?? []).map((d) => (
                    <SelectItem key={d.name} value={d.name}>
                      {d.name} - {datasetItemLabel(d)}
                    </SelectItem>
                  ))}
                  {pendingExamples.length > 0 && (
                    <SelectGroup>
                      <SelectLabel>{t("imageTrain.examplesGroup")}</SelectLabel>
                      {pendingExamples.map((ex) => (
                        <SelectItem key={ex.id} value={`${EXAMPLE_PREFIX}${ex.id}`}>
                          {shortExampleLabel(ex.label)} - {t("imageTrain.exampleImagesCount", { count: ex.image_cap })}
                        </SelectItem>
                      ))}
                    </SelectGroup>
                  )}
                  <SelectItem value={UPLOAD_DATASET}>{isH3 ? t("imageTrain.uploadNewClips") : t("imageTrain.uploadNewImages")}</SelectItem>
                </SelectContent>
              </Select>
              {!uploadMode && selectedDataset && (
                <>
                  <input
                    ref={addInputRef}
                    type="file"
                    multiple
                    accept={DATASET_FILE_ACCEPT}
                    className="hidden"
                    aria-label={t("imageTrain.moreTrainingImages")}
                    onChange={(e) => {
                      const files = Array.from(e.target.files ?? []);
                      e.target.value = "";
                      void uploadTo(dataset, files);
                    }}
                  />
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    className="shrink-0 gap-1.5 text-xs"
                    onClick={() => addInputRef.current?.click()}
                    disabled={uploading}
                  >
                    <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
                    {uploading ? t("imageTrain.uploading") : t("imageTrain.add")}
                  </Button>
                  <FolderPickButton disabled={uploading} onPick={() => pickFolder(dataset)} />
                </>
              )}
            </div>
            <input
              ref={folderInputRef}
              type="file"
              multiple
              {...({ webkitdirectory: "", directory: "" } as object)}
              className="hidden"
              aria-label={t("imageTrain.trainingImageFolder")}
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                e.target.value = "";
                void uploadTo(folderTarget.current, files, folderCreatesDataset.current);
              }}
            />
            {importingId && (
              <p className="text-ui-11 text-muted-foreground">
                {t("imageTrain.importingExample", { name: examples.find((e) => e.id === importingId)?.label ?? "" })}
              </p>
            )}

            {uploadMode ? (
              <div className={cn(fieldClass, "pb-4")}>
                <Label className="text-xs font-normal text-muted-foreground">
                  {isH3 ? t("imageTrain.nameForClips") : t("imageTrain.nameForImages")}
                </Label>
                <div className="flex items-center gap-2">
                  <Input
                    value={uploadName}
                    placeholder={isH3 ? "my-clips" : "my-photos"}
                    spellCheck={false}
                    onChange={(e) => {
                      uploadNameEdited.current = true;
                      setUploadName(e.target.value);
                    }}
                    className="h-8 min-w-0 flex-1 text-xs"
                    aria-label={t("imageTrain.newDatasetNameAria")}
                  />
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept={DATASET_FILE_ACCEPT}
                    className="hidden"
                    aria-label={t("imageTrain.trainingImageFiles")}
                    onChange={(e) => {
                      const files = Array.from(e.target.files ?? []);
                      e.target.value = "";
                      void uploadTo(uploadName.trim(), files, createsDataset);
                    }}
                  />
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    className="shrink-0 gap-1.5 text-xs"
                    onClick={() => {
                      if (!uploadName.trim()) {
                        toast.error("Give the dataset a folder name, e.g. my-style-photos.");
                        return;
                      }
                      fileInputRef.current?.click();
                    }}
                    disabled={uploading || namesLoading || namesUnavailable || takenName !== null}
                  >
                    <HugeiconsIcon icon={Upload01Icon} className="size-3.5" />
                    {uploading ? t("imageTrain.uploading") : t("imageTrain.upload")}
                  </Button>
                  <FolderPickButton
                    disabled={uploading || namesLoading || namesUnavailable || takenName !== null}
                    onPick={() => {
                      if (!uploadName.trim()) {
                        toast.error("Give the dataset a folder name, e.g. my-style-photos.");
                        return;
                      }
                      pickFolder(uploadName.trim(), createsDataset);
                    }}
                  />
                </div>
                {takenName && (
                  <div className="flex items-center gap-2 text-ui-11 text-destructive">
                    <p className="leading-snug">{takenNameMessage}</p>
                    {takenNameUnlisted && (
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        className="h-6 shrink-0 px-2 text-ui-11"
                        onClick={() => {
                          setUploadName(takenName);
                          setContinuationDatasetName(takenName);
                        }}
                      >
                        {t("imageTrain.addToIt")}
                      </Button>
                    )}
                  </div>
                )}
                {namesUnavailable && (
                  <div className="flex items-center gap-2 text-ui-11 text-destructive">
                    <span>{t("imageTrain.couldNotLoadSets")}</span>
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      className="h-6 px-2 text-ui-11"
                      onClick={() => void refreshInfo()}
                    >
                      {t("imageTrain.retry")}
                    </Button>
                  </div>
                )}
                <p className="text-ui-11 leading-snug text-muted-foreground">
                  {isTauri ? t("imageTrain.pickFilesOrFolder") : t("imageTrain.pickOrDropFiles")}{" "}
                  {isH3
                    ? t("imageTrain.captionNoteClips")
                    : page === "video"
                      ? t("imageTrain.captionNoteVideoStills")
                      : t("imageTrain.captionNoteImages")}
                </p>
              </div>
            ) : (
              selectedDataset && (
                <>
                  {selectedDataset.image_count > 0 && !gridOpen && (
                    <DatasetShowcase
                      dataset={dataset}
                      imageCount={selectedDataset.image_count}
                      refreshKey={gridRefresh}
                      onBrowse={() => setGridOpen(true)}
                      onChanged={() => void refreshInfo()}
                    />
                  )}
                  {selectedDataset.image_count > 0 && (
                    <>
                      <LabelingGridToggle
                        count={selectedDataset.image_count}
                        open={gridOpen}
                        onToggle={() => setGridOpen((o) => !o)}
                      />
                      {gridOpen && (
                        <DatasetLabelingGrid
                          dataset={dataset}
                          refreshKey={gridRefresh}
                          onCountsChanged={() => void refreshInfo()}
                        />
                      )}
                    </>
                  )}
                  {selectedDataset.caption_count === 0 && !gridOpen && (
                    <p className="text-ui-11 leading-snug text-muted-foreground">
                      {t("imageTrain.noCaptionsYet")}
                    </p>
                  )}
                </>
              )
            )}

            <ExampleDatasetCards
              examples={pendingExamples}
              busyId={importingId}
              onImport={(ex) => void importExample(ex)}
              className={cn(!uploadMode && "pt-3")}
            />
          </div>

          {fullyCaptioned ? (
            <p className="text-ui-11 leading-snug text-muted-foreground">
              {t("imageTrain.fullyCaptioned", { name: selectedDataset?.name ?? "" })}
            </p>
          ) : (
            <div className={fieldClass}>
              <FieldLabel hint={t("imageTrain.triggerPromptHint")}>
                {t("imageTrain.triggerPrompt")}
              </FieldLabel>
              <Input
                value={instancePrompt}
                aria-label={t("imageTrain.triggerPrompt")}
                placeholder={isH3 ? t("imageTrain.triggerPlaceholderClip") : t("imageTrain.triggerPlaceholderImage")}
                onChange={(e) => setInstancePrompt(e.target.value)}
                className="h-8 text-xs"
              />
            </div>
          )}
          <div className={fieldClass}>
            <FieldLabel
              hint={t("imageTrain.adapterNameHint", {
                page: family?.is_video ? t("imageTrain.pageVideo") : t("imageTrain.pageImages"),
              })}
            >
              {t("imageTrain.adapterName")}
            </FieldLabel>
            <Input
              value={outputDir}
              aria-label={t("imageTrain.adapterName")}
              placeholder="my-style"
              spellCheck={false}
              onChange={(e) => setOutputDir(e.target.value)}
              className="h-8 text-xs"
            />
          </div>

        </SettingsScroller>
        <div
          data-tour="images-train-start"
          className="relative z-10 flex shrink-0 justify-center pt-0.5 pb-4 pl-8 pr-8"
        >
          <Button
            variant="dark"
            type="button"
            className="relative z-10 disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100"
            onClick={onStart}
            disabled={starting || uploading || running || familyUntrainable}
          >
            {starting
              ? t("imageTrain.starting")
              : running
                ? runProgress.preparing ? t("imageTrain.preparingTraining") : t("imageTrain.trainingInProgress")
                : familyUntrainable
                  ? t("imageTrain.notSupportedOnGpu")
                  : t("imageTrain.startTraining")}
          </Button>
        </div>
      </div>

      <div className="@container hover-scrollbar relative flex min-w-0 flex-1 flex-col gap-5 pb-7 pl-10 pr-1.5 pt-4 @[50rem]:overflow-y-auto @[50rem]:pt-[calc(42px*var(--ui-space-scale,1))]">
        {viewRun && !hasRun ? (
          <>
            <div className="flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold">
                  {t("imageTrain.previousRunTitle", { name: viewRun.adapter || viewRun.job_id.slice(0, 8) })}
                </span>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => setViewRun(null)}
                >
                  {t("imageTrain.back")}
                </Button>
              </div>
              <div className="grid grid-cols-2 gap-3 @min-[440px]:grid-cols-4">
                <Stat label={t("imageTrain.statStatus")} value={viewRun.status} />
                <Stat label={t("imageTrain.statSteps")} value={`${viewRun.step}/${viewRun.total_steps}`} />
                <Stat
                  label={t("imageTrain.statAvgLoss")}
                  value={viewRun.avg_loss != null ? viewRun.avg_loss.toFixed(4) : "-"}
                />
                <Stat
                  label={t("imageTrain.statPeakVram")}
                  value={
                    viewRun.peak_memory_gb != null
                      ? `${viewRun.peak_memory_gb.toFixed(1)} GB`
                      : "-"
                  }
                />
              </div>
              <p className="text-ui-11 text-muted-foreground">
                {viewRun.family ? `${viewRun.family} - ` : ""}
                {viewRun.base_model || ""}
                {viewRun.ended_at
                  ? ` - ${new Date(viewRun.ended_at * 1000).toLocaleString()}`
                  : ""}
              </p>
              {viewRun.status !== "completed" && viewRun.message && (
                <p className="text-ui-11 break-words text-destructive">{viewRun.message}</p>
              )}
              <div className="flex flex-wrap items-center gap-2">
                {viewRun.saved && viewRun.catalog_path && canDeployFamily(viewRun.family || "") && (
                  <Button
                    type="button"
                    size="sm"
                    onClick={() => deployRun(viewRun)}
                  >
                    {deployLabel(viewRun.family || "")}
                  </Button>
                )}
                {viewRun.saved && viewRun.catalog_path && (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => exportAdapter(viewRun.catalog_path as string)}
                  >
                    {t("imageTrain.export")}
                  </Button>
                )}
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => void onResume(viewRun.job_id)}
                  disabled={
                    !viewRun.can_resume || running || resumingJobId === viewRun.job_id
                  }
                  title={
                    viewRun.can_resume
                      ? undefined
                      : viewRun.resume_blocked_reason ||
                        t("imageTrain.noCheckpointToResume")
                  }
                >
                  {resumingJobId === viewRun.job_id
                    ? t("imageTrain.resuming")
                    : resumeLabel(viewRun)}
                </Button>
              </div>
            </div>
            <DiffusionCharts
              lossHistory={viewLossHistory}
              gradNormHistory={viewGradNormHistory}
            />
            <DiffusionSamples jobId={viewRun.job_id} samples={viewRun.samples} />
          </>
        ) : !hasRun ? (
          <>
            <div className="flex flex-col gap-4">
              <div className="mb-2 flex items-center justify-between">
                <div className="grid gap-1.5">
                  <span className="flex items-center gap-2 font-heading text-xl font-medium leading-none">
                    <HugeiconsIcon
                      icon={Settings01Icon}
                      className="size-[calc(18px*var(--ui-space-scale,1))] shrink-0"
                    />
                    {t("imageTrain.settingsTitle")}
                  </span>
                  <p className="text-xs leading-snug text-muted-foreground">
                    {t("imageTrain.settingsSubtitle")}
                  </p>
                </div>
                <span className="text-xs text-muted-foreground">
                  {t("imageTrain.appliedOnStart")}
                </span>
              </div>
              {trainingSettings}
              <p className="text-ui-11 leading-snug text-muted-foreground">
                {t("imageTrain.progressTakesOver")}
              </p>
            </div>

            {prevRuns.length > 0 && (
              <div className="flex flex-col gap-2 border-t border-border/60 pt-4">
                <span className="text-sm font-semibold">{t("imageTrain.previousRuns")}</span>
                <div className="flex flex-col divide-y divide-border/60">
                  {prevRuns.map((r) => (
                    <button
                      key={r.job_id}
                      type="button"
                      onClick={() => void openPrevRun(r.job_id)}
                      className="flex items-center justify-between gap-3 rounded-md px-1 py-2 text-left text-xs transition-colors hover:bg-muted/40"
                    >
                      <span className="min-w-0 truncate">
                        <span className="font-medium">
                          {r.adapter || r.job_id.slice(0, 8)}
                        </span>
                        <span className="text-muted-foreground">
                          {r.family ? ` ${r.family}` : ""} - {t("imageTrain.stepsSummary", { step: r.step, total: r.total_steps })}
                          {r.avg_loss != null ? `, ${t("imageTrain.avgLossSummary", { loss: r.avg_loss.toFixed(3) })}` : ""}
                        </span>
                      </span>
                      <span className="flex shrink-0 items-center gap-2">
                        {r.saved && (
                          <span className="rounded-full bg-primary/15 px-2 py-0.5 text-ui-10 text-primary">
                            {t("imageTrain.adapterSaved")}
                          </span>
                        )}
                        <span className="text-ui-10 uppercase tracking-wide text-muted-foreground">
                          {r.status}
                        </span>
                        <span className="text-ui-10 text-muted-foreground">
                          {r.ended_at ? new Date(r.ended_at * 1000).toLocaleString() : ""}
                        </span>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </>
        ) : (
          <>
            <div className="flex flex-col gap-3">
              <DiffusionRunProgress progress={runProgress} status={status} active={active} />
              {!runProgress.preparing && (
                <div className="grid grid-cols-2 gap-3 @min-[440px]:grid-cols-4">
                <Stat
                  label={t("imageTrain.statLoss")}
                  value={status?.loss != null ? status.loss.toFixed(4) : "-"}
                />
                <Stat
                  label={t("imageTrain.statAvgLoss")}
                  value={status?.avg_loss != null ? status.avg_loss.toFixed(4) : "-"}
                />
                <Stat
                  label={t("imageTrain.statSpeed")}
                  value={
                    status?.samples_per_second != null
                      ? `${status.samples_per_second.toFixed(2)} img/s`
                      : "-"
                  }
                />
                <Stat
                  label={t("imageTrain.statPeakVram")}
                  value={
                    status?.peak_memory_gb != null
                      ? `${status.peak_memory_gb.toFixed(1)} GB`
                      : "-"
                  }
                />
                </div>
              )}
              {blockSwapSummary && (
                <p className="text-ui-11 leading-snug text-muted-foreground">
                  {t("imageTrain.blockSwapStatus", { summary: blockSwapSummary })}
                </p>
              )}
              {running && (
                <Button
                  type="button"
                  variant="destructive"
                  className="w-full"
                  onClick={() => setStopDialogOpen(true)}
                  disabled={stopRequested}
                >
                  {stopRequested ? t("imageTrain.stopping") : t("imageTrain.stopTraining")}
                </Button>
              )}
              {!running &&
                status &&
                terminalStatuses.includes(status.status) &&
                !completed &&
                !stoppedWithAdapter && (
                  <div className="flex flex-wrap gap-2">
                    {liveRunSummary?.can_resume && status.job_id && (
                      <Button
                        variant="dark"
                        type="button"
                        className="flex-1"
                        onClick={() => void onResume(status.job_id as string)}
                        disabled={resumingJobId === status.job_id}
                      >
                        {resumingJobId === status.job_id
                          ? t("imageTrain.resuming")
                          : resumeLabel(liveRunSummary)}
                      </Button>
                    )}
                    <Button
                      type="button"
                      variant="outline"
                      className="flex-1"
                      onClick={() => setDismissedJobId(status.job_id)}
                    >
                      {t("imageTrain.backToSettings")}
                    </Button>
                  </div>
                )}
            </div>

            {(completed || stoppedWithAdapter) && (
              <div className="flex flex-col gap-2 border-t border-border/60 pt-4">
                <span className="text-sm font-semibold">
                  {completed ? t("imageTrain.adapterReady") : t("imageTrain.partialAdapterSaved")}
                </span>
                <p className="text-ui-11 text-muted-foreground">
                  {completed
                    ? t("imageTrain.trainedSummary")
                    : t("imageTrain.stoppedEarlySummary")}
                  {status?.family ? ` (${status.family})` : ""}
                  {status?.catalog_path
                    ? t("imageTrain.addedToLoraPicker")
                    : t("imageTrain.loadFromPathBelow")}
                  {status?.lora_path && (
                    <span className="mt-1 block break-all">{t("imageTrain.savedPath", { path: status.lora_path })}</span>
                  )}
                  {status?.ema_path && (
                    <span className="mt-1 block break-all">{t("imageTrain.emaAdapterPath", { path: status.ema_path })}</span>
                  )}
                </p>
                <div className="mt-1 flex flex-wrap gap-2">
                  {liveDeploy?.catalog_path && canDeployFamily(liveDeploy.family || "") && (
                    <Button type="button" size="sm" onClick={() => deployRun(liveDeploy)}>
                      {deployLabel(liveDeploy.family || "")}
                    </Button>
                  )}
                  {status?.catalog_path && (
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      onClick={() => exportAdapter(status.catalog_path as string)}
                    >
                      {t("imageTrain.export")}
                    </Button>
                  )}
                  {!completed && status?.job_id && (
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      onClick={() => void onResume(status.job_id as string)}
                      disabled={
                        !liveRunSummary?.can_resume ||
                        running ||
                        resumingJobId === status.job_id
                      }
                      title={
                        liveRunSummary?.can_resume
                          ? undefined
                          : liveRunSummary?.resume_blocked_reason ||
                            status.resume_blocked_reason ||
                            t("imageTrain.savingCheckpoint")
                      }
                    >
                      {resumingJobId === status.job_id
                        ? t("imageTrain.resuming")
                        : resumeLabel(
                            liveRunSummary ?? { checkpoint_step: status.checkpoint_step },
                          )}
                    </Button>
                  )}
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => status && setDismissedJobId(status.job_id)}
                  >
                    {t("imageTrain.trainAnother")}
                  </Button>
                </div>
              </div>
            )}

            {!runProgress.preparing && lossHistory.length > 0 && (
              <DiffusionCharts lossHistory={lossHistory} gradNormHistory={gradNormHistory} />
            )}
            {status?.job_id ? (
              <DiffusionSamples jobId={status.job_id} samples={status.samples} />
            ) : null}
          </>
        )}
      </div>

      <AlertDialog open={replaceAsk !== null} onOpenChange={(open) => !open && replaceAsk?.answer(null)}>
        <AlertDialogContent overlayClassName="bg-background/40">
          <AlertDialogHeader>
            <AlertDialogTitle>
              {asked === 1 ? t("imageTrain.replaceOneTitle") : t("imageTrain.replaceManyTitle", { count: asked })}
            </AlertDialogTitle>
            <AlertDialogDescription className="break-words">
              {replaceAsk && replaceAsk.names.length > 0 && (
                <>
                  "{replaceAsk.dataset}" already has {replaceAsk.names.slice(0, 3).join(", ")}
                  {replaceAsk.names.length > 3 ? ` and ${replaceAsk.names.length - 3} more` : ""}.{" "}
                </>
              )}
              {replaceAsk && replaceAsk.captions.length > 0 ? (
                <>
                  {replaceAsk.names.length > 0
                    ? "Replace also overwrites these captions"
                    : `Replace overwrites these captions in "${replaceAsk.dataset}"`}
                  , which differ from the new files, and any edits made to them:
                  <span className="mt-2 block max-h-[30dvh] overflow-y-auto">{replaceAsk.captions.join(", ")}</span>
                </>
              ) : (
                "The new file takes its place and keeps its caption. To keep both, cancel and rename the new one."
              )}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("imageTrain.cancel")}</AlertDialogCancel>
            {replaceAsk?.canKeep && (
              <AlertDialogAction onClick={() => replaceAsk.answer("keep")}>{t("imageTrain.keepMyCaptions")}</AlertDialogAction>
            )}
            <AlertDialogAction
              variant={replaceAsk?.captions.length ? "destructive" : "dark"}
              onClick={() => replaceAsk?.answer("replace")}
            >
              {t("imageTrain.replace")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <AlertDialog open={stopDialogOpen} onOpenChange={setStopDialogOpen}>
        <AlertDialogContent overlayClassName="bg-background/40">
          <AlertDialogHeader>
            <AlertDialogTitle>{t("imageTrain.stopDialogTitle")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("imageTrain.stopDialogDesc")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter className="flex-wrap items-center">
            <AlertDialogCancel>{t("imageTrain.continueTraining")}</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => void onStop(false)}>
              {t("imageTrain.stopWithoutSaving")}
            </AlertDialogAction>
            <AlertDialogAction onClick={() => void onStop(true)}>
              {t("imageTrain.stopAndSave")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
});

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className={cn("rounded-lg border border-border/60 bg-muted/20 px-2.5 py-1.5")}>
      <div className="text-ui-10 uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className="text-sm font-medium tabular-nums">{value}</div>
    </div>
  );
}
