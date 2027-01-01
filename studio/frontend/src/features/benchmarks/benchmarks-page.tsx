// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Benchmarks: sweep load settings on the loaded GGUF; saved runs on History.

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  type InferenceStatusResponse,
  fetchGgufStagedMetadata,
  useChatRuntimeStore,
} from "@/features/chat";
import { benchmarkFetch } from "./lib/benchmark-account";
import { BenchmarkPage } from "@/features/benchmark/benchmark-page";
import { EvalsModelPicker } from "@/features/benchmark/components/evals-model-picker";
import { useEvalsModel } from "@/features/benchmark/use-evals-model";
import { useSystemInfo } from "@/hooks/use-system";
import { cn } from "@/lib/utils";
import { ChartAverageIcon, GpuIcon, RamMemoryIcon } from "@hugeicons/core-free-icons";
import {
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { adoptLoadedModel, getChatModelStatus } from "./api/chat-base";
import { EmptyPanel } from "./components/bench-parts";
import { BENCH_CARD, BENCH_GRID } from "./components/bench-ui";
import { HistoryGrid } from "./components/history-grid";
import { RunResults } from "./components/results-panel";
import { RunFooter, RunSummary } from "./components/run-preview";
import { RunningPanel } from "./components/running-panel";
import {
  SetupPanel,
  StatPill,
  SweepsModelPicker,
} from "./components/setup-panel";
import { TuneVerdictCard } from "./components/tune-section";
import { useLocale } from "@/i18n";
import { ago } from "./lib/ago";
import {
  type ModelShape,
  modelShort,
  residentContextTop,
} from "./lib/bench-math";
import { machineGpus } from "./lib/machine-gpus";
import { useBenchmarksStore } from "./stores/benchmarks-store";

function useLoadedModel(paused: boolean): InferenceStatusResponse | null {
  const [status, setStatus] = useState<InferenceStatusResponse | null>(null);
  useEffect(() => {
    if (paused) return;
    const controller = new AbortController();
    let issued = 0;
    let latest = 0;
    const read = () => {
      const poll = ++issued;
      const { params: { checkpoint }, activeGgufVariant } = useChatRuntimeStore.getState();
      const current = () => {
        const state = useChatRuntimeStore.getState();
        return !controller.signal.aborted && poll >= latest && !state.modelLoading &&
          checkpoint === state.params.checkpoint && activeGgufVariant === state.activeGgufVariant;
      };
      return getChatModelStatus(controller.signal)
        .then(async (next) => {
          if (!current()) return;
          latest = poll;
          const accepted = await adoptLoadedModel(next, current);
          if (accepted && !controller.signal.aborted && poll === latest) setStatus(next);
        })
        .catch(() => undefined);
    };
    void read();
    const timer = window.setInterval(read, 5000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [paused]);
  return status;
}

interface Backend {
  name: string | null;
  tag: string | null;
}

const BACKEND_NAME: Record<string, string> = {
  cuda: "CUDA",
  rocm: "ROCm",
  vulkan: "Vulkan",
  metal: "Metal",
  cpu: "CPU",
  sycl: "SYCL",
};

function useLlamaBackend(): Backend {
  const [b, setB] = useState<Backend>({ name: null, tag: null });
  useEffect(() => {
    void benchmarkFetch("/api/llama/backend")
      .then((res) => (res.ok ? res.json() : null))
      .then((llama: Record<string, unknown> | null) => {
        const name = typeof llama?.backend === "string" ? llama.backend : null;
        setB({
          name: name ? (BACKEND_NAME[name.toLowerCase()] ?? name) : null,
          tag:
            typeof llama?.installed_tag === "string"
              ? llama.installed_tag
              : null,
        });
      })
      .catch(() => undefined);
  }, []);
  return b;
}

const gb = (n: number) => (n >= 10 ? Math.round(n) : Math.round(n * 10) / 10);

/** GPUs, VRAM, RAM, CPU and llama.cpp backend. Polls while idle; a run holds the last
 * reading so the probe doesn't compete with what's being measured. */
function MachinePills({ polling }: { polling: boolean }): ReactElement {
  const sys = useSystemInfo({ pollMs: polling ? 5000 : 0 });
  const backend = useLlamaBackend();
  // llama.cpp's device list, which differs from torch's when it runs on Vulkan.
  const gpu = sys.inference_gpu?.available ? sys.inference_gpu : sys.gpu;
  const { cards, totalGb: vramTotal, shared } = machineGpus(gpu);
  const names = cards.map((d) => d.name ?? "GPU");
  const ramTotal = sys.memory.total_gb;
  const ramUsed = Math.max(0, ramTotal - sys.memory.available_gb);
  const threads = sys.cpu.logical_count;

  const gpuLabel =
    names.length === 0
      ? null
      : new Set(names).size === 1
        ? names.length > 1
          ? `${names.length}× ${names[0]}`
          : names[0]
        : `${names[0]} +${names.length - 1}`;
  const perDevice = (gpu?.devices ?? [])
    .map(
      (d, i) =>
        `GPU ${d.index ?? i}: ${d.name ?? "GPU"}${
          d.memory_total_gb
            ? ` · ${d.vram_used_gb != null ? `${gb(d.vram_used_gb)} / ` : ""}${gb(d.memory_total_gb)} GB`
            : ""
        }`,
    )
    .join("\n");

  const machine = [
    perDevice,
    ramTotal > 0 ? `RAM: ${gb(ramUsed)} / ${gb(ramTotal)} GB` : "",
    threads > 0 ? `CPU: ${threads} threads` : "",
    backend.name
      ? `llama.cpp: ${backend.name}${backend.tag ? ` ${backend.tag}` : ""}`
      : "",
  ]
    .filter(Boolean)
    .join("\n");

  return (
    <>
      {gpuLabel ? (
        <StatPill
          icon={GpuIcon}
          value={gpuLabel}
          label={
            vramTotal > 0
              ? `${gb(vramTotal)} GB${shared ? " shared" : ""}`
              : undefined
          }
          title={machine}
        />
      ) : (
        ramTotal > 0 && (
          <StatPill
            icon={RamMemoryIcon}
            value={`${gb(ramTotal)} GB`}
            label="RAM"
            title={machine}
          />
        )
      )}
    </>
  );
}

type BenchTab = "benchmark" | "quality" | "history";

function BenchSubNav({
  value,
  runCount,
}: {
  value: BenchTab;
  runCount: number;
}): ReactElement {
  const items: ReadonlyArray<{
    value: BenchTab;
    label: ReactNode;
    disabled: boolean;
  }> = [
    { value: "benchmark", label: "Config sweeps", disabled: false },
    { value: "quality", label: "Evals", disabled: false },
    {
      value: "history",
      label: (
        <>
          History
          {runCount > 0 && (
            <span className="ml-1.5 font-normal tabular-nums text-muted-foreground">
              {runCount}
            </span>
          )}
        </>
      ),
      disabled: false,
    },
  ];
  return (
    <TabsList
      unstyled={true}
      className="flex min-w-0 flex-1 flex-wrap items-center justify-start gap-3 text-ui-13 tracking-nav sm:gap-6"
    >
      {items.map((item) => {
        const active = value === item.value;
        return (
          <TabsTrigger
            key={item.value}
            value={item.value}
            disabled={item.disabled}
            indicatorClassName="hidden"
            className={cn(
              "relative h-9 flex-none select-none rounded-none border-0 px-0 py-0 text-ui-13 transition-colors disabled:cursor-not-allowed disabled:opacity-40",
              "after:pointer-events-none after:absolute after:inset-x-0 group-data-[orientation=horizontal]/tabs:after:-bottom-px after:h-[2px] after:rounded-full after:bg-foreground after:transition-opacity",
              active
                ? "font-semibold text-foreground after:opacity-100"
                : "text-muted-foreground hover:text-foreground after:opacity-0",
            )}
          >
            {item.label}
          </TabsTrigger>
        );
      })}
    </TabsList>
  );
}

/** Layer counts (offload sweep) and context window (context sweep): the loaded model's from
 * status, a picked one's from its GGUF header. */
function useModelShape(
  status: InferenceStatusResponse | null,
  model: string | null,
  variant: string | null,
): {
  shape: ModelShape | null;
  contextLength: number | null;
  pending: boolean;
  error: string | null;
  retry: () => void;
} {
  const [picked, setPicked] = useState<{
    key: string;
    shape: ModelShape;
    contextLength: number | null;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  const key = model ? `${model}\u0000${variant ?? ""}` : null;
  useEffect(() => {
    if (!model || !key) return;
    let cancelled = false;
    setError(null);
    void fetchGgufStagedMetadata({ model_path: model, gguf_variant: variant }, benchmarkFetch)
      .then((m) => {
        if (!cancelled)
          setPicked({
            key,
            shape: { layers: m.layerCount, moeLayers: m.moeLayerCount },
            contextLength: m.contextLength,
          });
      })
      // Recorded, or the rows stay pending and Run stays disabled with no reason shown.
      .catch((err) =>
        cancelled
          ? undefined
          : setError(err instanceof Error ? err.message : String(err)),
      );
    return () => {
      cancelled = true;
    };
  }, [model, variant, key, attempt]);
  if (key) {
    const p = picked?.key === key ? picked : null;
    return {
      shape: p?.shape ?? null,
      contextLength: p?.contextLength ?? null,
      // Run stays blocked while the header is missing; an error ends the wait and offers a retry.
      pending: !p && !error,
      error: p ? null : error,
      retry,
    };
  }
  if (!status?.active_model)
    return {
      shape: null,
      contextLength: null,
      pending: false,
      error: null,
      retry,
    };
  return {
    shape: {
      layers: status.n_layers ?? null,
      moeLayers: status.n_moe_layers ?? null,
    },
    contextLength: null,
    pending: false,
    error: null,
    retry,
  };
}

export function BenchmarksPage(): ReactElement {
  const live = useBenchmarksStore((s) => s.live);
  const runs = useBenchmarksStore((s) => s.runs);
  const runsLoaded = useBenchmarksStore((s) => s.runsLoaded);
  const loaded = useBenchmarksStore((s) => s.loaded);
  const selectedRunId = useBenchmarksStore((s) => s.selectedRunId);
  const refreshRuns = useBenchmarksStore((s) => s.refreshRuns);
  const selectRun = useBenchmarksStore((s) => s.selectRun);
  const start = useBenchmarksStore((s) => s.start);
  const cancel = useBenchmarksStore((s) => s.cancel);
  const error = useBenchmarksStore((s) => s.error);
  const status = useLoadedModel(Boolean(live));
  const locale = useLocale();
  const config = useBenchmarksStore((s) => s.config);
  const choosePreset = useBenchmarksStore((s) => s.choosePreset);
  const {
    shape,
    contextLength: pickedContext,
    pending: pickedPending,
    error: shapeError,
    retry: retryShape,
  } = useModelShape(
    status,
    config.tuneModel ?? null,
    config.tuneVariant ?? null,
  );
  // A picked model sweeps its own context window; while its header loads, fall back to chat's.
  const residentContext = residentContextTop(status);
  const maxContext = config.tuneModel
    ? (pickedContext ?? residentContext)
    : residentContext;
  // The offload rows are scaled to the model, so a new model or a late shape rebuilds them.
  const shapeKey = shape ? `${shape.layers}/${shape.moeLayers}` : "";
  const offloadSweep = config.sweep === "offload";
  useEffect(() => {
    if (offloadSweep && !live && shapeKey)
      choosePreset("offload", maxContext, shape);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the shape's value
  }, [offloadSweep, shapeKey]);
  const contextSweep = config.sweep === "context";
  useEffect(() => {
    if (contextSweep && !live && maxContext)
      choosePreset("context", maxContext, shape);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the resolved window
  }, [contextSweep, maxContext]);
  const [tab, setTab] = useState<BenchTab>("benchmark");
  const evals = useEvalsModel(tab === "quality");
  const resultsRef = useRef<HTMLDivElement | null>(null);
  // Switching tabs keeps the scroll, and on a phone the results sit below the setup, so bring them
  // up. Beside the setup they are already in view, and scrolling would only push the title off.
  const showResults = useCallback(() => {
    setTab("benchmark");
    window.requestAnimationFrame(() => {
      const top = resultsRef.current?.getBoundingClientRect().top ?? 0;
      if (top < 0 || top > window.innerHeight / 2)
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }, []);

  useEffect(() => {
    if (!runsLoaded) void refreshRuns();
  }, [runsLoaded, refreshRuns]);

  // Runs can finish or disappear in another tab while this page stays mounted.
  useEffect(() => {
    if (tab !== "history") return;
    const refresh = () => void refreshRuns();
    refresh();
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, [tab, refreshRuns]);

  const shownId = selectedRunId ?? runs[0]?.id ?? null;
  useEffect(() => {
    if (shownId && !loaded[shownId]) void selectRun(shownId);
  }, [shownId, loaded, selectRun, runs]);
  const shown = live ? live.run : shownId ? (loaded[shownId] ?? null) : null;
  const latestId = runs[0]?.id ?? null;
  const nextModel = modelShort(config.tuneModel ?? status?.active_model ?? "");
  const changed =
    shown !== null &&
    !live &&
    (config.sweep !== shown.config.sweep ||
      (nextModel !== "" && nextModel !== modelShort(shown.model)));

  // Offload and context rows follow the picked model's header, so Run waits for it.
  const rowsPending = pickedPending && (offloadSweep || contextSweep);
  // Without its context window the rows would be built on the resident model's (maxContext above).
  const pickedContextMissing =
    Boolean(config.tuneModel) &&
    contextSweep &&
    !pickedPending &&
    !shapeError &&
    pickedContext === null;
  const rowsError =
    shapeError && (offloadSweep || contextSweep)
      ? shapeError
      : pickedContextMissing
        ? "Couldn't read this model's context window. Retry, or pick another model."
        : null;
  const footer = (
    <RunFooter
      status={status}
      metadataPending={rowsPending}
      metadataError={rowsError}
      onRetryMetadata={retryShape}
      onRun={() => void start()}
    />
  );

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <Tabs
        value={tab}
        onValueChange={(v) => setTab(v as BenchTab)}
        className="contents"
      >
        <div className="mx-auto flex w-full max-w-[calc(1180px*var(--ui-space-scale,1))] 3xl:max-w-[calc(1440px*var(--ui-space-scale,1))] 4xl:max-w-[calc(1760px*var(--ui-space-scale,1))] flex-col gap-7 page-top px-5 pb-20 max-sm:px-4 sm:px-9">
          <header className="font-heading flex flex-col gap-5">
            <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
              <div className="flex flex-col gap-0.5">
                <h1 className="page-title">
                  Benchmarks
                </h1>
                <p className="text-sm text-muted-foreground">
                  Find the fastest settings for the model you have loaded, on
                  this machine
                </p>
              </div>
              <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
                <MachinePills polling={!live} />
                {tab === "quality" && <EvalsModelPicker evals={evals} />}
                {tab === "benchmark" && (
                  <SweepsModelPicker status={status} locked={Boolean(live)} />
                )}
              </div>
            </div>
            <div className="flex min-w-0 flex-wrap items-center gap-3 border-b border-border/60">
              <BenchSubNav value={tab} runCount={runs.length} />
            </div>
          </header>

          {error && (
            <p
              role="alert"
              className="rounded-xl bg-destructive/10 px-4 py-2.5 text-ui-12p5 text-destructive"
            >
              {error}
            </p>
          )}

          <TabsContent value="benchmark" className="mt-0">
            <div className="@container/bench">
              <div className={BENCH_GRID}>
                {live ? (
                  <RunningPanel
                    run={live.run}
                    progress={live.progress}
                    onStop={cancel}
                  />
                ) : (
                  <SetupPanel
                    maxContext={maxContext}
                    shape={shape}
                    summary={<RunSummary status={status} />}
                    footer={footer}
                  />
                )}
                <div
                  ref={resultsRef}
                  className={cn("min-w-0 scroll-mt-6", !shown && "self-stretch")}
                >
                  {shown ? (
                    <RunResults
                      key={shown.id}
                      run={shown}
                      live={Boolean(live)}
                      when={live ? undefined : ago(shown.createdAt, locale)}
                      note={
                        changed && shown.id === latestId
                          ? "setup changed since"
                          : null
                      }
                      onLatest={
                        !live && latestId && shown.id !== latestId
                          ? () => void selectRun(latestId)
                          : null
                      }
                    >
                      {shown.config.sweep === "tune" && (
                        <TuneVerdictCard run={shown} />
                      )}
                    </RunResults>
                  ) : shownId ? (
                    <div className={cn(BENCH_CARD, "h-80 animate-pulse")} />
                  ) : (
                    <EmptyPanel
                      icon={ChartAverageIcon}
                      title="No runs yet"
                      body={`${config.sweep === "tune" ? "Press Run auto-tune" : "Pick a sweep and press Run"}. The chart fills in here as each setting finishes.`}
                    />
                  )}
                </div>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="quality" className="mt-0">
            <BenchmarkPage evals={evals} />
          </TabsContent>

          <TabsContent value="history" className="mt-0">
            <HistoryGrid
              onOpen={(id) => {
                void selectRun(id);
                showResults();
              }}
            />
          </TabsContent>
        </div>
      </Tabs>
    </div>
  );
}
