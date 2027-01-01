// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// llama-bench: llama.cpp's own pp/tg benchmark on the picked GGUF.

import { LogPopover } from "@/components/log-popover";
import { SegmentedTabsList } from "@/components/segmented-tabs";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { SELECT_TRIGGER_CLASS } from "@/components/ui/select-trigger-class";
import { Tabs } from "@/components/ui/tabs";
import { useLocale } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { stripAnsi } from "@/lib/strip-ansi";
import { cn } from "@/lib/utils";
import {
  Copy01Icon,
  Delete02Icon,
  Rocket01Icon,
  SpeedTrain01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { toast } from "sonner";
import {
  type ReactElement,
  useEffect,
  useMemo,
} from "react";
import { BarChart } from "../components/bar-chart";
import {
  CountInput,
  EmptyPanel,
  ErrorNote,
  Field,
  MetaRow,
  MoreSettings,
  ResultsHeading,
  RunClock,
  RunningCard,
  ScrollX,
  SettingLine,
  SetupCard,
} from "../components/bench-parts";
import {
  BENCH_CARD,
  BENCH_GRID,
  HAIRLINE,
  RUN_BUTTON,
} from "../components/bench-ui";
import { niceMax } from "../components/chart-math";
import { useFamilyColors } from "../components/family-colors";
import { StatStrip, StatTile } from "../components/stat-tile";
import { ago } from "../lib/ago";
import { modelShort } from "../lib/bench-math";
import type {
  LlamaBenchConfig,
  LlamaBenchMeta,
  LlamaBenchRow,
} from "./llama-bench-api";
import { runEnding, toLlamaBenchMarkdown } from "./llama-bench-markdown";
import { isRunning, useLlamaBenchStore } from "./llama-bench-store";

const PROMPT_SIZES = [128, 512, 1024, 2048, 4096, 8192];
const GEN_SIZES = [32, 64, 128, 256, 512];
const DEPTHS = [0, 4096, 16384, 32768];
const FA_OPTIONS = [
  { value: "auto", label: "Auto" },
  { value: "on", label: "On" },
  { value: "off", label: "Off" },
] as const;

const tokens = (n: number) => (n >= 1024 ? `${n / 1024}K` : String(n));
const depthText = (n: number) => (n === 0 ? "Empty" : tokens(n));
const modelLine = (model: string, variant: string | null) =>
  [modelShort(model), variant].filter(Boolean).join(" · ");
const rate = (n: number) =>
  n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2);
/** The spread, to as many digits as the speed it belongs to. */
const spread = (row: LlamaBenchRow) => {
  const digits = row.avg_ts >= 100 ? 0 : row.avg_ts >= 10 ? 1 : 2;
  return `± ${(row.stddev_ts || 0).toFixed(digits)}`;
};

/** A set of sizes behind one field, ticked in its menu; at least one stays on unless `allowNone`. */
function SizeMenu({
  label,
  options,
  value,
  onChange,
  allowNone = false,
  format = tokens,
}: {
  label: string;
  options: number[];
  value: number[];
  onChange: (next: number[]) => void;
  allowNone?: boolean;
  format?: (n: number) => string;
}): ReactElement {
  const text = value.map(format).join(", ") || "None";
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          data-size="default"
          aria-label={`${label}: ${text}`}
          className={cn(SELECT_TRIGGER_CLASS, "w-full tabular-nums")}
        >
          <span
            className={cn(
              "truncate",
              value.length === 0 && "text-muted-foreground",
            )}
          >
            {text}
          </span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={2}
            className="size-4 text-muted-foreground"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent sideOffset={4}>
        {options.map((n) => {
          const on = value.includes(n);
          return (
            <DropdownMenuCheckboxItem
              key={n}
              checked={on}
              disabled={on && value.length === 1 && !allowNone}
              className="tabular-nums"
              onSelect={(e) => e.preventDefault()}
              onCheckedChange={() =>
                onChange(
                  (on ? value.filter((x) => x !== n) : [...value, n]).sort(
                    (a, b) => a - b,
                  ),
                )
              }
            >
              {n === 0 ? format(n) : `${format(n)} tokens`}
            </DropdownMenuCheckboxItem>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function testCount(c: LlamaBenchConfig): number {
  return (c.prompt_tokens.length + c.gen_tokens.length) * c.depths.length;
}

function LlamaBenchSetup({
  model,
  variant,
}: {
  model: string | null;
  variant: string | null;
}): ReactElement {
  const config = useLlamaBenchStore((s) => s.config);
  const setConfig = useLlamaBenchStore((s) => s.setConfig);
  const available = useLlamaBenchStore((s) => s.available);
  const loaded = useLlamaBenchStore((s) => s.loaded);
  const restores = useLlamaBenchStore((s) => s.restores);
  const start = useLlamaBenchStore((s) => s.start);
  const count = testCount(config);

  return (
    <SetupCard
      summary={
        <>
          <MetaRow label="Tests" value={count} />
          <MetaRow label="Measured runs" value={count * config.repetitions} />
          <MetaRow
            label="Chat's model"
            value={restores ? "Reloads when done" : "Unloads for the run"}
            title={
              restores
                ? "Chat's model is unloaded during the run and loaded back after."
                : "Chat's model is unloaded for the run. Load it in chat again afterwards."
            }
          />
        </>
      }
      footer={
        <Button
          size="lg"
          className={RUN_BUTTON}
          disabled={available === false || !(model ?? loaded) || count === 0}
          onClick={() => void start(model ? { model, variant } : null)}
        >
          <HugeiconsIcon
            icon={Rocket01Icon}
            strokeWidth={1.75}
            className="size-4"
          />
          {(model ?? loaded) ? "Run llama-bench" : "Pick a GGUF first"}
        </Button>
      }
    >
      <Field
        label="Prompt sizes"
        hint="Prompt processing (pp): how fast the model reads a prompt this many tokens long."
      >
        <SizeMenu
          label="Prompt sizes"
          options={PROMPT_SIZES}
          value={config.prompt_tokens}
          allowNone={config.gen_tokens.length > 0}
          onChange={(prompt_tokens) => setConfig({ prompt_tokens })}
        />
      </Field>
      <Field
        label="Generation sizes"
        hint="Text generation (tg): how fast the model writes this many tokens."
      >
        <SizeMenu
          label="Generation sizes"
          options={GEN_SIZES}
          value={config.gen_tokens}
          allowNone={config.prompt_tokens.length > 0}
          onChange={(gen_tokens) => setConfig({ gen_tokens })}
        />
      </Field>
      <Field
        label="Context depth"
        hint="Runs each test with this many tokens already in the KV cache, to see how speed falls off as a chat gets long."
      >
        <SizeMenu
          label="Context depth"
          options={DEPTHS}
          value={config.depths}
          onChange={(depths) => setConfig({ depths })}
          format={depthText}
        />
      </Field>
      <MoreSettings
        summary={`${config.repetitions} run${config.repetitions === 1 ? "" : "s"}, flash attn ${config.flash_attn}`}
      >
        <SettingLine label="Repetitions" hint="Runs per test, averaged.">
          <CountInput
            label="Repetitions"
            value={config.repetitions}
            min={1}
            max={20}
            step={1}
            onCommit={(repetitions) => setConfig({ repetitions })}
          />
        </SettingLine>
        <SettingLine label="Flash attn">
          <Tabs
            value={config.flash_attn}
            onValueChange={(v) =>
              setConfig({ flash_attn: v as LlamaBenchConfig["flash_attn"] })
            }
            className="contents"
          >
            <SegmentedTabsList
              value={config.flash_attn}
              options={FA_OPTIONS}
              ariaLabel="Flash attention"
              size="compact"
              className="w-36"
            />
          </Tabs>
        </SettingLine>
      </MoreSettings>
      {available === false && (
        <p className="rounded-lg bg-wash-5 px-3 py-2.5 text-ui-12 leading-relaxed text-muted-foreground">
          This llama.cpp install doesn't include llama-bench. It comes with the
          next llama.cpp update: when Settings offers one, update and it shows
          up here.
        </p>
      )}
    </SetupCard>
  );
}

/** The setup column while a run is going. */
function LlamaBenchRunning(): ReactElement {
  const job = useLlamaBenchStore((s) => s.job);
  const cancel = useLlamaBenchStore((s) => s.cancel);
  const stopping = useLlamaBenchStore((s) => s.stoppingId === s.job?.id);
  // The last run's job is still there until this one's first status lands.
  const running = job?.status === "running" ? job : null;
  // Finished but still running: the server is loading chat's model back.
  const restoring = running !== null && running.finishedAt !== null;
  const fraction =
    running && running.total > 0 ? running.done / running.total : 0;
  const config = running?.config;
  return (
    <RunningCard
      eyebrow={
        running && running.total > 0 && !restoring
          ? `Test ${Math.min(running.done + 1, running.total)} of ${running.total}`
          : "Running"
      }
      title={running?.stage || "Starting llama-bench"}
      fraction={fraction}
      clock={
        running && <RunClock since={running.createdAt} fraction={fraction} />
      }
      stopNote={
        running && running.log.length > 0 ? (
          <RunLog log={running.log} />
        ) : undefined
      }
      stopping={stopping}
      onStop={
        running && !restoring
          ? () => {
              void cancel(running.id);
            }
          : undefined
      }
    >
      {running && config && (
        <>
          <MetaRow
            label="Model"
            value={modelLine(running.model, running.ggufVariant)}
            title={running.model}
          />
          <MetaRow
            label="Prompt sizes"
            value={config.prompt_tokens.map(tokens).join(", ") || "None"}
          />
          <MetaRow
            label="Generation sizes"
            value={config.gen_tokens.map(tokens).join(", ") || "None"}
          />
          <MetaRow
            label="Context depth"
            value={config.depths.map(depthText).join(", ")}
          />
          <MetaRow label="Repetitions" value={config.repetitions} />
          <MetaRow
            label="Flash attn"
            value={FA_OPTIONS.find((o) => o.value === config.flash_attn)?.label}
          />
        </>
      )}
    </RunningCard>
  );
}

/** pp and tg differ by an order of magnitude, so each gets its own scale. */
function RateBars({
  title,
  rows,
  color,
  alignWith,
}: {
  title: string;
  rows: LlamaBenchRow[];
  color: string;
  alignWith: string[];
}): ReactElement | null {
  if (rows.length === 0) return null;
  const max = niceMax(
    Math.max(...rows.map((r) => r.avg_ts + (r.stddev_ts || 0))),
  );
  return (
    <div className={cn("border-t p-5 first:border-t-0", HAIRLINE)}>
      <BarChart
        title={title}
        groups={[
          {
            label: title,
            rows: rows.map((r) => ({
              key: r.test,
              label: r.test,
              value: r.avg_ts,
              low: r.avg_ts - (r.stddev_ts || 0),
              high: r.avg_ts + (r.stddev_ts || 0),
              color,
              tail: spread(r),
              tip: [
                `${title} · ${r.test}`,
                `${rate(r.avg_ts)} ${spread(r)} tok/s`,
                `${r.samples_ts.map(rate).join(", ")} tok/s`,
              ],
            })),
          },
        ]}
        max={max}
        alignWith={alignWith}
        format={(v) => `${rate(v)} tok/s`}
        axisLabel="Tokens / sec"
      />
    </div>
  );
}

function gib(bytes: number | null | undefined): string | null {
  return bytes ? (bytes / 1024 ** 3).toFixed(1) : null;
}

function Results({
  rows,
  meta,
  model,
  variant,
  when,
  live,
}: {
  rows: LlamaBenchRow[];
  meta: LlamaBenchMeta;
  model: string;
  variant: string | null;
  when?: string;
  live: boolean;
}): ReactElement {
  const pp = rows.filter((r) => r.n_prompt > 0);
  const tg = rows.filter((r) => r.n_gen > 0);
  const best = (rs: LlamaBenchRow[]) =>
    rs.reduce<LlamaBenchRow | null>(
      (a, r) => (!a || r.avg_ts > a.avg_ts ? r : a),
      null,
    );
  const palette = useFamilyColors();
  const tests = rows.map((r) => r.test);
  const bestPp = best(pp);
  const bestTg = best(tg);
  return (
    <div className="flex flex-col gap-4">
      <ResultsHeading
        title={modelLine(model, variant)}
        meta={[
          runEnding(meta, rows.length),
          meta.backends,
          meta.gpu_info,
          meta.build_number ? `llama.cpp b${meta.build_number}` : null,
          when,
        ]
          .filter(Boolean)
          .join(" · ")}
      >
        {!live && (
          <Button
            variant="ghost"
            size="sm"
            className="gap-1.5 text-muted-foreground hover:text-foreground"
            onClick={async () => {
              if (await copyToClipboard(toLlamaBenchMarkdown(rows, meta)))
                toast.success("Copied as llama-bench's markdown table");
            }}
          >
            <HugeiconsIcon
              icon={Copy01Icon}
              strokeWidth={1.75}
              className="size-3.5"
            />
            Copy as markdown
          </Button>
        )}
      </ResultsHeading>
      <StatStrip>
        <BestTile
          label="Prompt processing"
          row={bestPp}
          of={pp.length}
          live={live}
        />
        <BestTile
          label="Generation"
          row={bestTg}
          of={tg.length}
          live={live}
        />
        <StatTile
          label="Model size"
          value={gib(meta.model_size) ?? "–"}
          unit={meta.model_size ? "GiB" : undefined}
          detail={meta.model_type ?? undefined}
          detailTitle={meta.model_type ?? undefined}
        />
      </StatStrip>
      <section className={cn(BENCH_CARD, "min-w-0")}>
        <RateBars
          title="Prompt processing"
          rows={pp}
          color={palette.mtp}
          alignWith={tests}
        />
        <RateBars
          title="Generation"
          rows={tg}
          color={palette.ngram}
          alignWith={tests}
        />
      </section>
    </div>
  );
}

function BestTile({
  label,
  row,
  of,
  live,
}: {
  label: string;
  row: LlamaBenchRow | null;
  of: number;
  live: boolean;
}): ReactElement {
  return (
    <StatTile
      label={label}
      value={row ? rate(row.avg_ts) : "–"}
      unit={row ? "tok/s" : undefined}
      detail={
        row
          ? of > 1
            ? `Best at ${row.test}`
            : row.test
          : live
            ? "No result yet"
            : "Not measured"
      }
    />
  );
}

function SavedRuns(): ReactElement | null {
  const runs = useLlamaBenchStore((s) => s.runs);
  const shownId = useLlamaBenchStore((s) => s.shownId);
  const show = useLlamaBenchStore((s) => s.show);
  const remove = useLlamaBenchStore((s) => s.remove);
  const deleteError = useLlamaBenchStore((s) => s.deleteError);
  const locale = useLocale();
  if (runs.length === 0) return null;
  const current = shownId ?? runs[0]?.id;
  return (
    <section className={cn(BENCH_CARD, "overflow-hidden pt-5")}>
      <h2 className="flex items-baseline gap-2 px-5 text-ui-14 font-semibold tracking-tight text-foreground">
        Past runs
        <span className="text-ui-12 font-normal tracking-normal tabular-nums text-muted-foreground">
          {runs.length}
        </span>
      </h2>
      {deleteError && <ErrorNote>{deleteError}</ErrorNote>}
      <ScrollX className="@container/runs mt-3">
        <table className="w-full border-collapse text-ui-12">
          <thead>
            <tr className="text-left text-ui-11 text-muted-foreground [&>th]:whitespace-nowrap [&>th]:px-3 [&>th]:pb-2 [&>th]:font-normal [&>th:first-child]:pl-5">
              <th>Model</th>
              <th className="text-right">
                Prompt<span className="@max-lg/runs:hidden"> processing</span>
              </th>
              <th className="text-right">Generation</th>
              <th className="text-right @max-lg/runs:hidden">Ran</th>
              <th aria-label="Delete" />
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const ending = runEnding(r.meta, r.outcomes.length);
              return (
                <tr
                  key={r.id}
                  className={cn(
                    "group border-t tabular-nums transition-colors [&>td]:whitespace-nowrap [&>td]:px-3 [&>td:first-child]:pl-5",
                    HAIRLINE,
                    r.id === current ? "bg-muted/60" : "hover:bg-muted/40",
                  )}
                >
                  <td>
                    <button
                      type="button"
                      onClick={() => show(r.id)}
                      aria-pressed={r.id === current}
                      className="flex w-full flex-wrap items-baseline gap-x-2 whitespace-normal py-2.5 text-left text-foreground"
                    >
                      {modelLine(r.model, r.ggufVariant)}
                      {ending && (
                        <span className="text-ui-11 text-muted-foreground">
                          {ending}
                        </span>
                      )}
                    </button>
                  </td>
                  <RateCell row={r.outcomes.find((x) => x.n_prompt > 0)} />
                  <RateCell row={r.outcomes.find((x) => x.n_gen > 0)} />
                  <td className="text-right text-muted-foreground @max-lg/runs:hidden">
                    {ago(r.createdAt, locale)}
                  </td>
                  <td className="w-10 !pl-0 text-right">
                    <button
                      type="button"
                      aria-label="Delete run"
                      onClick={() => void remove(r.id)}
                      className="grid size-7 place-items-center rounded-full text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-destructive group-hover:opacity-100 focus-visible:opacity-100 pointer-coarse:opacity-100"
                    >
                      <HugeiconsIcon
                        icon={Delete02Icon}
                        strokeWidth={1.75}
                        className="size-3.5"
                      />
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </ScrollX>
    </section>
  );
}

function RunLog({ log }: { log: string[] }): ReactElement {
  return (
    <LogPopover
      text={log.map(stripAnsi).join("\n")}
      showLabel="Show log"
      hideLabel="Hide log"
    />
  );
}

function RateCell({ row }: { row?: LlamaBenchRow }): ReactElement {
  return (
    <td className="text-right">
      {row ? (
        <>
          <span className="mr-2 text-muted-foreground @max-lg/runs:hidden">
            {row.test}
          </span>
          <span className="font-semibold text-foreground">
            {rate(row.avg_ts)}
          </span>
        </>
      ) : (
        <span className="text-muted-foreground">–</span>
      )}
    </td>
  );
}

/** The llama-bench tab. `model`/`variant` are the header pick, or null for chat's model. */
export function LlamaBenchTab({
  model,
  variant,
}: {
  model: string | null;
  variant: string | null;
}): ReactElement {
  const job = useLlamaBenchStore((s) => s.job);
  const busy = useLlamaBenchStore(isRunning);
  const starting = useLlamaBenchStore((s) => s.starting);
  const error = useLlamaBenchStore((s) => s.error);
  const locale = useLocale();
  const runs = useLlamaBenchStore((s) => s.runs);
  const shownId = useLlamaBenchStore((s) => s.shownId);
  const refresh = useLlamaBenchStore((s) => s.refresh);
  const loadRuns = useLlamaBenchStore((s) => s.loadRuns);
  useEffect(() => void loadRuns(), [loadRuns]);
  // Slower while idle: enough to notice a run started on another device.
  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), busy ? 1000 : 5000);
    return () => window.clearInterval(timer);
  }, [refresh, busy]);

  // The error can also be a refused start, which has no log.
  const failedLog =
    job?.status === "error" && error?.startsWith(job.error ?? "llama-bench failed")
      ? job.log
      : [];

  // A run in flight shows its rows as they land; otherwise the picked saved run, or the newest.
  const shown = useMemo(() => {
    if (starting) return null;
    if (job && (busy || (job.unsaved && !shownId)))
      return job.rows.length
        ? {
            rows: job.rows,
            meta: job.meta,
            model: job.model,
            variant: job.ggufVariant,
            createdAt: job.createdAt,
          }
        : null;
    const run = runs.find((r) => r.id === shownId) ?? runs[0];
    return run
      ? {
          rows: run.outcomes,
          meta: run.meta,
          model: run.model,
          variant: run.ggufVariant,
          createdAt: run.createdAt,
        }
      : null;
  }, [job, busy, starting, runs, shownId]);

  return (
    <div className="@container/bench">
      <div className={BENCH_GRID}>
        {busy ? (
          <LlamaBenchRunning />
        ) : (
          <LlamaBenchSetup model={model} variant={variant} />
        )}
        <div
          className={cn(
            "flex min-w-0 flex-col gap-4",
            !shown && runs.length === 0 && "self-stretch",
          )}
        >
          {error && (
            <ErrorNote>
              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
                <span className="min-w-0 break-words">{error}</span>
                {failedLog.length > 0 && <RunLog log={failedLog} />}
              </div>
            </ErrorNote>
          )}
          {shown ? (
            <Results
              rows={shown.rows}
              meta={shown.meta}
              model={shown.model}
              variant={shown.variant}
              when={busy ? undefined : ago(shown.createdAt, locale)}
              live={busy}
            />
          ) : (
            <EmptyPanel
              icon={SpeedTrain01Icon}
              title={busy ? "Waiting on the first test" : "No llama-bench runs yet"}
              body={
                busy
                  ? "Each result shows up here as it finishes."
                  : "Pick sizes and press Run. llama.cpp's own benchmark measures how fast this machine reads prompts and writes tokens."
              }
            />
          )}
          {/* Rows land above it, and picking a run does nothing until this one ends. */}
          {!busy && <SavedRuns />}
        </div>
      </div>
    </div>
  );
}
