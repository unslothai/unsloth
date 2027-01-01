// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import {
  EmptyPanel,
  ErrorNote,
} from "@/features/benchmarks/components/bench-parts";
import { BENCH_CARD, HAIRLINE } from "@/features/benchmarks/components/bench-ui";
import { useDebouncedValue } from "@/hooks";
import { useT } from "@/i18n";
import { isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  ArrowLeftIcon,
  CancelCircleIcon,
  CheckmarkCircle01Icon,
  Delete02Icon,
  RefreshIcon,
  Search01Icon,
  WorkHistoryIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type BenchmarkRunDetail,
  type BenchmarkRunMetric,
  type BenchmarkRunSummary,
  type BenchmarkSampleResult,
  deleteBenchmarkRun,
  exportBenchmarkRuns,
  getBenchmarkRunDetail,
  listBenchmarkRuns,
} from "../api/benchmark-api";
import { GraphDialog } from "./benchmark-graph-dialog";
import { deleteEach } from "../lib/delete-runs";
import { getDefaultScore, runHeadline } from "../lib/run-headline";
import { metricName, modelName } from "../lib/score-bars";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";

const NON_METRIC_PATTERNS = new Set([
  "sample_len",
  "num_samples",
  "n_samples",
  "effective_samples",
  "alias",
  "name",
  "bootstrap_iters",
]);

function isDisplayMetric(m: { name: string }): boolean {
  const lower = m.name.toLowerCase().trim();
  if (NON_METRIC_PATTERNS.has(lower)) {
    return false;
  }
  if (lower.startsWith("sample_len")) {
    return false;
  }
  return true;
}

function formatMetricValue(m: BenchmarkRunMetric): string {
  if (m.score >= 0 && m.score <= 1) {
    return (m.score * 100).toFixed(1);
  }
  if (Number.isInteger(m.score)) {
    return String(m.score);
  }
  return m.score.toFixed(m.score < 1 ? 4 : 1);
}

// Same units as the score beside it: points on a 0-100 score, else 4 significant digits.
function formatStderr(m: BenchmarkRunMetric): string | null {
  const err = m.stderr != null ? Number.parseFloat(m.stderr) : Number.NaN;
  if (!Number.isFinite(err)) return null;
  return m.score >= 0 && m.score <= 1 ? (err * 100).toFixed(1) : String(Number(err.toPrecision(4)));
}

function formatDate(iso: string): string {
  try {
    const date = new Date(iso);
    const thisYear = date.getFullYear() === new Date().getFullYear();
    return date.toLocaleDateString(undefined, {
      day: "numeric",
      month: "short",
      year: thisYear ? undefined : "numeric",
    });
  } catch {
    return iso;
  }
}

type SortOption =
  | "date_desc"
  | "date_asc"
  | "score_desc"
  | "score_asc"
  | "task_asc"
  | "model_asc";

function sortRuns(
  runs: BenchmarkRunSummary[],
  sort: SortOption,
): BenchmarkRunSummary[] {
  const sorted = [...runs];
  switch (sort) {
    case "date_desc":
      return sorted.sort(
        (a, b) =>
          new Date(b.created_at).getTime() - new Date(a.created_at).getTime(),
      );
    case "date_asc":
      return sorted.sort(
        (a, b) =>
          new Date(a.created_at).getTime() - new Date(b.created_at).getTime(),
      );
    case "score_desc":
      return sorted.sort((a, b) => {
        const sa = getDefaultScore(a) ?? -1;
        const sb = getDefaultScore(b) ?? -1;
        return sb - sa;
      });
    case "score_asc":
      return sorted.sort((a, b) => {
        const sa = getDefaultScore(a) ?? -1;
        const sb = getDefaultScore(b) ?? -1;
        return sa - sb;
      });
    case "task_asc":
      return sorted.sort((a, b) => a.task.localeCompare(b.task));
    case "model_asc":
      return sorted.sort((a, b) => a.model.localeCompare(b.model));
    default:
      return sorted;
  }
}

function filterRuns(
  runs: BenchmarkRunSummary[],
  query: string,
): BenchmarkRunSummary[] {
  if (!query.trim()) {
    return runs;
  }
  const tokens = query.toLowerCase().split(/\s+/).filter(Boolean);
  return runs.filter((r) => {
    const haystack = `${r.task} ${r.model}`.toLowerCase();
    return tokens.every((token) => haystack.includes(token));
  });
}

function RunRow({
  run,
  onSelect,
  onDelete,
  selected,
  onToggleSelect,
}: {
  run: BenchmarkRunSummary;
  onSelect: () => void;
  onDelete: () => void;
  selected: boolean;
  onToggleSelect: () => void;
}) {
  const t = useT();
  const score = getDefaultScore(run);

  return (
    <li
      className={cn(
        "group flex items-center gap-3 border-t px-5 transition-colors hover:bg-muted/40",
        HAIRLINE,
      )}
    >
      <Checkbox
        checked={selected}
        onCheckedChange={() => onToggleSelect()}
        aria-label={t("benchmark.history.selectRun")}
      />
      <button
        type="button"
        onClick={onSelect}
        className="flex min-w-0 flex-1 items-center gap-4 py-3 text-left"
      >
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate text-ui-13 font-medium text-foreground">
            {run.task}
          </span>
          <span
            className="truncate text-ui-12 text-muted-foreground"
            title={run.model}
          >
            {[
              modelName(run.model),
              t("benchmark.history.samples", { count: run.n_samples }),
              run.num_fewshot != null
                ? t("benchmark.history.shotCount", { count: run.num_fewshot })
                : null,
              formatDate(run.created_at),
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </span>
        <span
          className="shrink-0 font-heading text-ui-16 font-semibold tabular-nums tracking-[-0.02em] text-foreground"
          title={run.default_metric ?? undefined}
        >
          {score != null ? `${(score * 100).toFixed(1)}%` : "–"}
        </span>
      </button>
      <button
        type="button"
        onClick={onDelete}
        className="-mr-1.5 grid size-7 shrink-0 place-items-center rounded-full text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-destructive group-hover:opacity-100 focus-visible:opacity-100 pointer-coarse:opacity-100"
        title={t("common.delete")}
        aria-label={t("common.delete")}
      >
        <HugeiconsIcon
          icon={Delete02Icon}
          strokeWidth={1.75}
          className="size-3.5"
        />
      </button>
    </li>
  );
}

function SampleRow({ sample }: { sample: BenchmarkSampleResult }) {
  const t = useT();
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="border-t border-border/60 first:border-t-0 dark:border-background">
      <button
        type="button"
        onClick={() => setExpanded(!expanded)}
        className="flex w-full items-center gap-3 px-5 py-2.5 text-left text-ui-12 transition-colors hover:bg-muted/40"
      >
        <span className="shrink-0">
          {sample.score == null ? null : sample.correct ? (
            <HugeiconsIcon
              icon={CheckmarkCircle01Icon}
              className="size-4 text-emerald-500"
            />
          ) : (
            <HugeiconsIcon
              icon={CancelCircleIcon}
              className="size-4 text-red-400"
            />
          )}
        </span>
        <span className="line-clamp-1 flex-1 font-medium">
          Q{sample.doc_id + 1}: {sample.question}
        </span>
        <span className="max-w-[40%] shrink-0 truncate text-muted-foreground">
          {sample.response ?? t("benchmark.history.noResponse")}
        </span>
      </button>
      {expanded && (
        <div className="flex flex-col gap-3 bg-muted/30 px-5 py-3 text-ui-12 leading-relaxed">
          <div>
            <span className="text-ui-11p5 text-muted-foreground">
              {t("benchmark.history.question")}
            </span>
            <p className="mt-0.5 whitespace-pre-wrap text-foreground">
              {sample.question}
            </p>
          </div>
          <div>
            <span className="text-ui-11p5 text-muted-foreground">
              {t("benchmark.history.expected")}
            </span>
            <p className="mt-0.5 whitespace-pre-wrap text-emerald-700 dark:text-emerald-400">
              {sample.target}
            </p>
          </div>
          <div>
            <span className="text-ui-11p5 text-muted-foreground">
              {t("benchmark.history.got")}
            </span>
            <p className="mt-0.5 whitespace-pre-wrap text-amber-700 dark:text-amber-400">
              {sample.response ?? t("benchmark.history.noValidResponse")}
            </p>
          </div>
          {sample.raw_response && (
            <div>
              <span className="text-ui-11p5 text-muted-foreground">
                {t("benchmark.history.rawOutput")}
              </span>
              <p className="mt-0.5 whitespace-pre-wrap text-muted-foreground">
                {sample.raw_response}
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function Action({
  className,
  ...props
}: Pick<
  ComponentProps<typeof Button>,
  "className" | "children" | "onClick" | "disabled"
>) {
  return (
    <Button
      variant="ghost"
      size="sm"
      className={cn(
        "gap-1.5 text-muted-foreground hover:text-foreground",
        className,
      )}
      {...props}
    />
  );
}

/** One run in full: its score, every metric, then each sample. */
function RunFacts({ detail }: { detail: BenchmarkRunDetail }) {
  const t = useT();
  const headline = runHeadline(detail, t("benchmark.history.accuracy"));
  const metrics = detail.metrics.filter(isDisplayMetric);
  // A lone metric is the headline already, so only its error is left to say.
  const [only] = metrics;
  const error = metrics.length === 1 ? formatStderr(only) : null;
  return (
    <section className={cn(BENCH_CARD, "overflow-hidden")}>
      <div className="flex items-start justify-between gap-6 p-5">
        <div className="flex min-w-0 flex-col gap-0.5">
          <h3 className="[overflow-wrap:anywhere] font-heading text-ui-18 font-semibold leading-tight tracking-[-0.02em] text-foreground">
            {/* Task names are long and joined by underscores, so a line breaks after one. */}
            {detail.task.split(/(?<=_)/).map((part, i) => (
              <Fragment key={`${i}-${part}`}>
                {part}
                <wbr />
              </Fragment>
            ))}
          </h3>
          <p
            className="text-ui-12p5 text-muted-foreground"
            title={detail.model}
          >
            {modelName(detail.model)}
            {detail.num_fewshot != null && " · "}
            {detail.num_fewshot != null &&
              t("benchmark.history.shotCount", { count: detail.num_fewshot })}
            {" · "}
            <span className="whitespace-nowrap">
              {formatDate(detail.created_at)}
            </span>
          </p>
        </div>
        <div className="flex shrink-0 flex-col items-end gap-0.5">
          <span className="font-heading text-ui-21 font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground">
            {headline.pct != null ? `${headline.pct.toFixed(1)}%` : "–"}
          </span>
          <span className="text-ui-11p5 tabular-nums text-muted-foreground">
            {[metricName(headline.label), headline.detail, error && `±${error}`]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </div>
      </div>
      {metrics.length > 1 && (
        <dl
          className={cn(
            "flex flex-wrap gap-x-5 gap-y-1 border-t px-5 py-3 text-ui-12 tabular-nums",
            HAIRLINE,
          )}
        >
          {metrics.map((m) => (
            <div key={m.name} className="flex items-baseline gap-1.5">
              <dt className="text-muted-foreground">{metricName(m.name)}</dt>
              <dd className="font-medium text-foreground">
                {formatMetricValue(m)}
                {m.score >= 0 && m.score <= 1 ? "%" : ""}
                {formatStderr(m) && (
                  <span className="ml-1 font-normal text-muted-foreground">
                    ±{formatStderr(m)}
                  </span>
                )}
              </dd>
            </div>
          ))}
        </dl>
      )}
      <h4
        className={cn(
          "border-t px-5 pb-2 pt-4 text-ui-12 font-medium text-muted-foreground",
          HAIRLINE,
        )}
      >
        {t("benchmark.history.perSampleResults", {
          count: detail.samples.length,
        })}
      </h4>
      <div className="max-h-[calc(500px*var(--ui-space-scale,1))] overflow-y-auto [scrollbar-width:thin]">
        {detail.samples.length === 0 ? (
          <p className="pb-8 pt-4 text-center text-ui-12 text-muted-foreground">
            {t("benchmark.history.noSampleData")}
          </p>
        ) : (
          detail.samples.map((s) => <SampleRow key={s.doc_id} sample={s} />)
        )}
      </div>
    </section>
  );
}

/** Back to the list, over one run or several side by side. */
function OpenedRuns({
  details,
  loading,
  onBack,
}: {
  details: BenchmarkRunDetail[];
  loading: boolean;
  onBack: () => void;
}) {
  const t = useT();
  return (
    <div className="flex flex-col gap-3">
      <Button
        variant="ghost"
        size="sm"
        onClick={onBack}
        className="relative z-10 -ml-2 self-start gap-1 text-muted-foreground hover:text-foreground"
      >
        <HugeiconsIcon icon={ArrowLeftIcon} className="size-4" />
        {t("benchmark.history.back")}
      </Button>
      {loading ? (
        <div className="flex items-center justify-center py-12">
          <Spinner className="size-5" />
        </div>
      ) : (
        // Room for the cards' shadow, which a scroller cuts off at its edge.
        <div className="-mx-6 -mt-6 -mb-9 flex gap-4 overflow-x-auto px-6 pt-6 pb-9">
          {details.map((detail) => (
            <div
              key={detail.id}
              className={cn(
                "min-w-0 flex-1",
                details.length > 1 &&
                  "min-w-[calc(340px*var(--ui-space-scale,1))]",
              )}
            >
              <RunFacts detail={detail} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function BenchmarkHistoryPanel() {
  const t = useT();
  const [runs, setRuns] = useState<BenchmarkRunSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<BenchmarkRunDetail | null>(
    null,
  );
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortOption>("date_desc");
  const debouncedSearch = useDebouncedValue(searchQuery, 200);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [graphOpen, setGraphOpen] = useState(false);
  const [exporting, setExporting] = useState(false);

  const displayRuns = useMemo(() => {
    return sortRuns(filterRuns(runs, debouncedSearch), sortBy);
  }, [runs, debouncedSearch, sortBy]);

  const toggleSelect = useCallback((id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  }, []);

  const clearSelection = useCallback(() => {
    setSelectedIds(new Set());
  }, []);

  const selectedRunObjects = useMemo(() => {
    return runs.filter((r) => selectedIds.has(r.id));
  }, [runs, selectedIds]);

  const [compareMode, setCompareMode] = useState(false);
  const [compareDetails, setCompareDetails] = useState<BenchmarkRunDetail[]>(
    [],
  );
  const [loadingCompare, setLoadingCompare] = useState(false);

  // An open or in-flight comparison is tied to all of its runs.
  const navigation = useRef<string[] | null>(null);
  // Only the latest refresh owns the list. Its snapshot can predate a deletion.
  const pendingList = useRef<Set<string> | null>(null);
  const fetchRuns = useCallback(async () => {
    const deleted = new Set<string>();
    pendingList.current = deleted;
    setLoading(true);
    setError(null);
    try {
      const data = await listBenchmarkRuns();
      if (pendingList.current !== deleted) return;
      const visible = data.runs.filter((run) => !deleted.has(run.id));
      const ids = new Set(visible.map((run) => run.id));
      setRuns(visible);
      setSelectedIds((prev) => new Set([...prev].filter((id) => ids.has(id))));
      if (navigation.current?.some((id) => !ids.has(id))) {
        navigation.current = null;
        setSelectedRun(null);
        setLoadingDetail(false);
        setCompareDetails([]);
        setLoadingCompare(false);
        setCompareMode(false);
      }
    } catch (err) {
      if (pendingList.current !== deleted) return;
      setError(
        err instanceof Error
          ? err.message
          : t("benchmark.history.failedToLoad"),
      );
    } finally {
      if (pendingList.current === deleted) {
        pendingList.current = null;
        setLoading(false);
      }
    }
  }, [t]);

  // On mount (even mid-run) and again when a run ends, which lands in the list.
  const running = useBenchmarkRuntimeStore(
    (s) => s.phase === "running" || s.phase === "starting",
  );
  useEffect(() => {
    fetchRuns();
  }, [fetchRuns, running]);

  const bumpRunsVersion = useBenchmarkRuntimeStore((s) => s.bumpRunsVersion);
  const refresh = useCallback(() => {
    void fetchRuns();
    bumpRunsVersion();
  }, [fetchRuns, bumpRunsVersion]);
  useEffect(() => {
    // Another tab may have deleted a result or finished while this tab was away.
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, [refresh]);

  const handleSelect = useCallback(
    async (runId: string) => {
      const request = [runId];
      navigation.current = request;
      setError(null);
      setLoadingDetail(true);
      setSelectedRun(null);
      try {
        const detail = await getBenchmarkRunDetail(runId);
        if (navigation.current === request) setSelectedRun(detail);
      } catch (err) {
        if (navigation.current !== request) return;
        setError(
          err instanceof Error
            ? err.message
            : t("benchmark.history.failedToLoadDetail"),
        );
      } finally {
        if (navigation.current === request) setLoadingDetail(false);
      }
    },
    [t],
  );

  const deleteRuns = useCallback(
    async (ids: string[]) => {
      const { deleted, failed } = await deleteEach(ids, deleteBenchmarkRun);
      for (const id of deleted) pendingList.current?.add(id);
      setRuns((prev) => prev.filter((r) => !deleted.has(r.id)));
      setSelectedRun((prev) => (prev && deleted.has(prev.id) ? null : prev));
      setSelectedIds((prev) => new Set([...prev].filter((id) => !deleted.has(id))));
      if (deleted.size > 0) bumpRunsVersion();
      setError(failed);
      setDeleteTarget(null);
    },
    [bumpRunsVersion],
  );
  const handleDelete = useCallback((runId: string) => deleteRuns([runId]), [deleteRuns]);
  const handleBulkDelete = useCallback(
    () => deleteRuns(Array.from(selectedIds)),
    [deleteRuns, selectedIds],
  );

  const startCompare = useCallback(async () => {
    const ids = Array.from(selectedIds);
    navigation.current = ids;
    setError(null);
    setLoadingCompare(true);
    const details: BenchmarkRunDetail[] = [];
    for (const id of ids) {
      try {
        const d = await getBenchmarkRunDetail(id);
        details.push(d);
      } catch (err) {
        if (navigation.current !== ids) return;
        setError(err instanceof Error ? err.message : t("benchmark.history.failedToLoadDetail"));
        setLoadingCompare(false);
        return;
      }
      if (navigation.current !== ids) return;
    }
    setCompareDetails(details);
    setLoadingCompare(false);
    setCompareMode(true);
    setSelectedIds(new Set());
  }, [selectedIds, t]);

  if (compareMode || loadingCompare) {
    return (
      <OpenedRuns
        details={compareDetails}
        loading={loadingCompare}
        onBack={() => {
          navigation.current = null;
          setLoadingCompare(false);
          setCompareMode(false);
          setCompareDetails([]);
        }}
      />
    );
  }

  if (selectedRun || loadingDetail) {
    return (
      <OpenedRuns
        details={selectedRun ? [selectedRun] : []}
        loading={loadingDetail}
        onBack={() => {
          navigation.current = null;
          setSelectedRun(null);
          setLoadingDetail(false);
        }}
      />
    );
  }

  const exportSelected = async () => {
    setExporting(true);
    try {
      await exportBenchmarkRuns(Array.from(selectedIds));
    } catch (err) {
      if (isDownloadCancelled(err)) return;
      toast.error(
        err instanceof Error ? err.message : t("benchmark.history.exportError"),
      );
    } finally {
      setExporting(false);
    }
  };

  if (!loading && runs.length === 0 && !error)
    return (
      <EmptyPanel
        icon={WorkHistoryIcon}
        title={t("benchmark.history.noResults")}
        body={t("benchmark.history.noResultsHint")}
      />
    );

  return (
    <section className={cn(BENCH_CARD, "overflow-hidden")}>
      <div className="flex flex-col gap-3 p-5 pb-4">
        <div className="flex min-h-9 flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <h2 className="flex items-baseline gap-2 text-ui-14 font-semibold tracking-tight text-foreground">
            {selectedIds.size > 0
              ? t("benchmark.history.selected", { count: selectedIds.size })
              : t("benchmark.history.title")}
            {selectedIds.size === 0 && !loading && (
              <span className="text-ui-12 font-normal tracking-normal tabular-nums text-muted-foreground">
                {displayRuns.length}{" "}
                {displayRuns.length !== 1
                  ? t("benchmark.history.runs")
                  : t("benchmark.history.run")}
              </span>
            )}
          </h2>
          <div className="-mr-2.5 flex flex-wrap items-center">
            {selectedIds.size > 0 ? (
              <>
                <Action onClick={() => setGraphOpen(true)}>
                  {t("benchmark.history.graph")}
                </Action>
                <Action onClick={startCompare} disabled={selectedIds.size < 2}>
                  {t("benchmark.history.compare")}
                </Action>
                <Action
                  onClick={() => void exportSelected()}
                  disabled={exporting}
                >
                  {exporting && <Spinner className="size-3" />}
                  {t("benchmark.history.export")}
                </Action>
                <Action
                  onClick={() => setDeleteTarget("bulk")}
                  className="hover:text-destructive"
                >
                  {t("common.delete")}
                </Action>
                <Action onClick={clearSelection}>
                  {t("benchmark.history.done")}
                </Action>
              </>
            ) : (
              <Action onClick={refresh} disabled={loading}>
                <HugeiconsIcon
                  icon={RefreshIcon}
                  strokeWidth={1.75}
                  className={cn("size-3.5", loading && "animate-spin")}
                />
                {t("benchmark.history.refresh")}
              </Action>
            )}
          </div>
        </div>

        {runs.length > 0 && (
          <div className="flex items-center gap-2">
            <div className="relative min-w-0 flex-1">
              <HugeiconsIcon
                icon={Search01Icon}
                className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground"
              />
              <Input
                placeholder={t("benchmark.history.searchPlaceholder")}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="h-8 pl-8 text-ui-12p5"
              />
            </div>
            <Select
              value={sortBy}
              onValueChange={(v) => setSortBy(v as SortOption)}
            >
              <SelectTrigger size="sm" className="w-auto gap-1.5 text-ui-12p5">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="date_desc">
                  {t("benchmark.history.sortDateDesc")}
                </SelectItem>
                <SelectItem value="date_asc">
                  {t("benchmark.history.sortDateAsc")}
                </SelectItem>
                <SelectItem value="score_desc">
                  {t("benchmark.history.sortScoreDesc")}
                </SelectItem>
                <SelectItem value="score_asc">
                  {t("benchmark.history.sortScoreAsc")}
                </SelectItem>
                <SelectItem value="task_asc">
                  {t("benchmark.history.sortTaskAsc")}
                </SelectItem>
                <SelectItem value="model_asc">
                  {t("benchmark.history.sortModelAsc")}
                </SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {error && <ErrorNote>{error}</ErrorNote>}
      </div>

      {loading && runs.length === 0 && (
        <div className="flex items-center justify-center py-8">
          <Spinner className="size-5" />
        </div>
      )}
      {runs.length > 0 && displayRuns.length === 0 && (
        <p
          className={cn(
            "border-t py-8 text-center text-ui-12 text-muted-foreground",
            HAIRLINE,
          )}
        >
          {t("benchmark.history.noMatches")}
        </p>
      )}
      {displayRuns.length > 0 && (
        <ul>
          {displayRuns.map((run) => (
            <RunRow
              key={run.id}
              run={run}
              onSelect={() => void handleSelect(run.id)}
              onDelete={() => setDeleteTarget(run.id)}
              selected={selectedIds.has(run.id)}
              onToggleSelect={() => toggleSelect(run.id)}
            />
          ))}
        </ul>
      )}

      <AlertDialog
        open={deleteTarget !== null}
        onOpenChange={(o) => {
          if (!o) {
            setDeleteTarget(null);
          }
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {deleteTarget === "bulk"
                ? t("benchmark.history.deleteBulkTitle")
                : t("benchmark.history.deleteTitle")}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {deleteTarget === "bulk"
                ? t("benchmark.history.deleteBulkDescription", {
                    count: selectedIds.size,
                  })
                : t("benchmark.history.deleteDescription")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              onClick={() => {
                if (deleteTarget === "bulk") {
                  handleBulkDelete();
                } else if (deleteTarget) {
                  handleDelete(deleteTarget);
                }
              }}
            >
              {t("common.delete")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <GraphDialog
        open={graphOpen}
        onOpenChange={setGraphOpen}
        selectedRuns={selectedRunObjects}
      />
    </section>
  );
}
