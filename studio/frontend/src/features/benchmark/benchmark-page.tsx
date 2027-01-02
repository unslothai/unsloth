// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
} from "@/components/ui/combobox";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { Rocket01Icon } from "@hugeicons/core-free-icons";
import {
  CountInput,
  Field,
  MetaRow,
  SettingLine,
  SetupCard,
} from "@/features/benchmarks/components/bench-parts";
import { BENCH_GRID, RUN_BUTTON } from "@/features/benchmarks/components/bench-ui";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useDebouncedValue } from "@/hooks";
import type { BenchmarkTaskConfig, BenchmarkTaskInfo } from "./api/benchmark-api";
import { fetchBenchmarkTaskConfig, fetchBenchmarkTasks } from "./api/benchmark-api";
import { fewshotParam, seedFewshot } from "./lib/fewshot";
import type { EvalsModel } from "./use-evals-model";
import {
  EvalRunNote,
  EvalRunningPanel,
} from "./components/benchmark-run-panel";
import { BenchmarkHistoryPanel } from "./components/benchmark-history-panel";
import { EvalScoreboard } from "./components/eval-scoreboard";
import {
  isBenchmarkPanelActive,
  useBenchmarkRuntimeStore,
} from "./stores/benchmark-runtime-store";
import { useChatRuntimeStore } from "@/features/chat";
import { pinnedCheckpoint, servedCheckpoint } from "@/features/hub";

/** The Evals tab of the Benchmarks page: lm-eval tasks on the model picked in the header. */
export function BenchmarkPage({ evals }: { evals: EvalsModel }) {
  const t = useT();

  const [batchSize, setBatchSize] = useState(0); // 0 = auto
  const [numFewshot, setNumFewshot] = useState<number | null>(null); // null = task default
  const [maxTokens, setMaxTokens] = useState(32768);

  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);

  // A pick made in the header pill closes a stale run panel: the results below it
  // belong to the model that was picked before.
  const pickedModelRef = useRef<string | null>(evals.selectedModel);
  useEffect(() => {
    const before = pickedModelRef.current;
    if (before !== evals.selectedModel) {
      pickedModelRef.current = evals.selectedModel;
      setPanelOpen(false);
      // A finished run holds the panel open by itself. Coming back to the page isn't a pick.
      const { isRunning: going, reset } = useBenchmarkRuntimeStore.getState();
      if (before && !going) reset();
    }
  }, [evals.selectedModel]);

  const [tasks, setTasks] = useState<BenchmarkTaskInfo[]>([]);
  const [loadingTasks, setLoadingTasks] = useState(true);
  const [selectedTask, setSelectedTask] = useState("mmlu");
  const [taskConfig, setTaskConfig] = useState<BenchmarkTaskConfig | null>(null);
  const fewshotSupported = taskConfig?.num_fewshot !== 0;

  useEffect(() => {
    let cancelled = false;
    setTaskConfig(null);
    // The previous task's count would ride along with this one's run.
    setNumFewshot(null);
    fetchBenchmarkTaskConfig(selectedTask)
      .then((cfg) => {
        if (!cancelled) {
          setTaskConfig(cfg);
          setNumFewshot((value) => value ?? seedFewshot(cfg.num_fewshot));
        }
      })
      .catch(() => {
        if (!cancelled) setTaskConfig(null);
      });
    return () => { cancelled = true; };
  }, [selectedTask]);
  const [taskSearch, setTaskSearch] = useState("");
  const taskAnchorRef = useRef<HTMLDivElement>(null);
  const selectingTaskRef = useRef(false);

  const [panelOpen, setPanelOpen] = useState(false);

  const runBenchmark = useBenchmarkRuntimeStore((s) => s.run);
  const resetBenchmarkRun = useBenchmarkRuntimeStore((s) => s.reset);
  const isRunning = useBenchmarkRuntimeStore((s) => s.isRunning);
  const runTask = useBenchmarkRuntimeStore((s) => s.task);
  const runModel = useBenchmarkRuntimeStore((s) => s.model);
  const panelActive = useBenchmarkRuntimeStore(isBenchmarkPanelActive);

  useEffect(() => {
    let cancelled = false;
    setLoadingTasks(true);
    fetchBenchmarkTasks()
      .then((data) => {
        if (!cancelled) {
          setTasks(data.tasks);
        }
      })
      .catch(() => {
        // the dropdown stays empty
      })
      .finally(() => {
        if (!cancelled) setLoadingTasks(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const debouncedTaskSearch = useDebouncedValue(taskSearch, 150);

  const taskIndex = useMemo(() => {
    const curated = new Set([
      "mmlu", "mmlu_pro", "gpqa_main_cot_zeroshot", "hellaswag",
      "arc_challenge", "winogrande", "gsm8k", "hendrycks_math",
      "ifeval", "truthfulqa_mc1", "truthfulqa_mc2", "longbench",
      "bbh", "bbh_fewshot", "bbh_zeroshot",
    ]);
    const curatedIds: string[] = [];
    const rest: Array<{ id: string; lowerId: string; lowerName: string }> = [];
    for (const t of tasks) {
      const entry = { id: t.id, lowerId: t.id.toLowerCase(), lowerName: t.name.toLowerCase() };
      if (curated.has(t.id)) {
        curatedIds.push(t.id);
      } else {
        rest.push(entry);
      }
    }
    return { curatedIds, rest };
  }, [tasks]);

  const taskItems = useMemo(() => {
    const q = debouncedTaskSearch.toLowerCase().trim();
    if (!q) {
      return [...taskIndex.curatedIds, ...taskIndex.rest.map((e) => e.id)].slice(0, 50);
    }

    const words = q.split(/\s+/).filter(Boolean);
    const starts: string[] = [];
    const contains: string[] = [];
    for (const { id, lowerId, lowerName } of taskIndex.rest) {
      const matchesAll = words.every((w) => lowerId.includes(w) || lowerName.includes(w));
      if (!matchesAll) continue;
      if (lowerId.startsWith(q) || lowerName.startsWith(q)) {
        starts.push(id);
      } else {
        contains.push(id);
      }
    }
    for (const id of taskIndex.curatedIds) {
      const lowerId = id.toLowerCase();
      const matchesAll = words.every((w) => lowerId.includes(w));
      if (!matchesAll) continue;
      if (lowerId.startsWith(q)) {
        starts.unshift(id);
      } else {
        starts.push(id);
      }
    }
    return [...starts, ...contains].slice(0, 50);
  }, [taskIndex, debouncedTaskSearch]);

  const handleStartAndOpenPanel = useCallback(() => {
    const model = evals.selectedModel;
    if (!model) return;
    if (!isRunning) {
      resetBenchmarkRun();
    }
    setPanelOpen(true);
    // Several models can be kept loaded: name the picked quant, not just its repo.
    const { loadedModels } = useChatRuntimeStore.getState();
    const variant = evals.activeGgufVariant;
    const served = pinnedCheckpoint(servedCheckpoint(loadedModels, model, variant), variant);
    void runBenchmark(served, selectedTask, {
      batch_size: batchSize > 0 ? String(batchSize) : "auto",
      num_fewshot: fewshotParam(numFewshot, fewshotSupported),
      max_tokens: maxTokens,
    });
  }, [evals.selectedModel, evals.activeGgufVariant, selectedTask, runBenchmark, isRunning, resetBenchmarkRun, batchSize, numFewshot, fewshotSupported, maxTokens]);

  const handleClosePanel = useCallback(() => {
    resetBenchmarkRun();
    setPanelOpen(false);
  }, [resetBenchmarkRun]);

  const showPanel = panelOpen || panelActive;

  return (
    <div className="@container/bench">
      <div className={BENCH_GRID}>
        {isRunning ? (
          <EvalRunningPanel task={runTask} model={runModel}>
            {panelOpen && (
              <>
                {fewshotSupported && (
                  <MetaRow
                    label={t("benchmark.numFewshotLabel")}
                    value={numFewshot ?? 0}
                  />
                )}
                <MetaRow
                  label={t("benchmark.batchSizeLabel")}
                  value={batchSize || t("benchmark.batchSizeAuto")}
                />
                <MetaRow
                  label={t("benchmark.maxTokensLabel")}
                  value={maxTokens.toLocaleString()}
                />
              </>
            )}
          </EvalRunningPanel>
        ) : (
          <SetupCard
            footer={
              <Button
                size="lg"
                className={RUN_BUTTON}
                disabled={
                  !evals.selectedModel || modelLoading || !!evals.loadingModel
                }
                onClick={handleStartAndOpenPanel}
              >
                <HugeiconsIcon
                  icon={Rocket01Icon}
                  strokeWidth={1.75}
                  className="size-4"
                />
                {evals.loadingModel
                  ? t("benchmark.loadingModel")
                  : t("benchmark.runButton")}
              </Button>
            }
          >
            <Field label={t("benchmark.taskLabel")}>
              {loadingTasks ? (
                <span className="flex h-9 items-center gap-2 text-ui-12 text-muted-foreground">
                  <Spinner className="size-3.5" />
                  {t("benchmark.loadingTasks")}
                </span>
              ) : (
                <div ref={taskAnchorRef}>
                  <Combobox
                    items={taskItems}
                    filteredItems={taskItems}
                    filter={null}
                    value={selectedTask}
                    onValueChange={(next) => {
                      if (next) setSelectedTask(next);
                    }}
                    onInputValueChange={(next) => {
                      if (selectingTaskRef.current) {
                        selectingTaskRef.current = false;
                        return;
                      }
                      setTaskSearch(next);
                    }}
                    itemToStringValue={(item) => {
                      const info = tasks.find((x) => x.id === item);
                      return info ? info.name : item;
                    }}
                    autoHighlight={true}
                  >
                    <ComboboxInput
                      placeholder={t("benchmark.searchTaskPlaceholder")}
                      className="w-full"
                      showClear={true}
                    />
                    <ComboboxContent anchor={taskAnchorRef}>
                      <ComboboxEmpty>{t("benchmark.noTasksFound")}</ComboboxEmpty>
                      <ComboboxList>
                        {taskItems.map((id) => {
                          const info = tasks.find((x) => x.id === id);
                          const tl = info?.task_type;
                          const typeLabel = !tl
                            ? null
                            : tl === "log_likelihood"
                              ? t("benchmark.taskTypeLogLikelihood")
                              : tl === "generation"
                                ? t("benchmark.taskTypeGeneration")
                                : tl;
                          return (
                            <ComboboxItem
                              key={id}
                              value={id}
                              onPointerDown={() => {
                                selectingTaskRef.current = true;
                              }}
                            >
                              <span className="truncate font-medium">
                                {info?.name ?? id}
                              </span>
                              {typeLabel && (
                                <span className="ml-2 shrink-0 text-xs text-muted-foreground">
                                  {typeLabel}
                                </span>
                              )}
                            </ComboboxItem>
                          );
                        })}
                      </ComboboxList>
                    </ComboboxContent>
                  </Combobox>
                </div>
              )}
            </Field>

            <div className="flex flex-col gap-2">
              <SettingLine label={t("benchmark.numFewshotLabel")}>
                {fewshotSupported ? (
                  <CountInput
                    label={t("benchmark.numFewshotLabel")}
                    value={numFewshot ?? 0}
                    min={0}
                    max={20}
                    step={1}
                    onCommit={setNumFewshot}
                  />
                ) : (
                  <span className="text-ui-11p5 text-muted-foreground">
                    {t("benchmark.fewshotNotSupported")}
                  </span>
                )}
              </SettingLine>
              <SettingLine label={t("benchmark.batchSizeLabel")}>
                <Input
                  type="number"
                  aria-label={t("benchmark.batchSizeLabel")}
                  value={batchSize > 0 ? String(batchSize) : ""}
                  onChange={(e) => {
                    const v = e.target.value;
                    setBatchSize(v === "" ? 0 : Math.max(0, Number(v) || 0));
                  }}
                  placeholder={t("benchmark.batchSizeAuto")}
                  min={0}
                  max={512}
                  step={1}
                  className="h-8 w-24 tabular-nums"
                />
              </SettingLine>
              <SettingLine label={t("benchmark.maxTokensLabel")}>
                <CountInput
                  label={t("benchmark.maxTokensLabel")}
                  value={maxTokens}
                  min={1024}
                  max={262144}
                  step={1024}
                  onCommit={setMaxTokens}
                />
              </SettingLine>
            </div>
          </SetupCard>
        )}

        <div className="flex min-w-0 flex-col gap-4 self-stretch">
          {showPanel && !isRunning && <EvalRunNote onClose={handleClosePanel} />}
          <EvalScoreboard />
          <BenchmarkHistoryPanel />
        </div>
      </div>
    </div>
  );
}
