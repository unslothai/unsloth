// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type SegmentedTabOption,
  SegmentedTabsList,
} from "@/components/segmented-tabs";
import { Button } from "@/components/ui/button";
import { Tabs } from "@/components/ui/tabs";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { DownloadCancelledError, downloadFile } from "@/lib/native-files";
import { cn } from "@/lib/utils";
import {
  type ReactElement,
  type ReactNode,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ChartAverageIcon,
  Download04Icon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { toast } from "sonner";
import {
  type AggRow,
  type BenchRun,
  type VariantState,
  SWEEP_TITLE,
  aggregate,
  depthSeries,
  familyOf,
  fmtMs,
  acceptText,
  fmtRate,
  ngramIdleNote,
  servedNote,
  sharedContext,
  footerLines,
  groupReasons,
  headline,
  highlights,
  inSentence,
  modelShort,
  outsideNote,
  rampingRows,
  runDetails,
  runSeries,
  toCsv,
  toMarkdown,
  vsBaselineText,
} from "../lib/bench-math";
import { BenchChart, type ChartKind, type PendingRow } from "./bench-chart";
import { EmptyPanel, ResultsHeading, ScrollX } from "./bench-parts";
import { BENCH_CARD, DETAILS_POPOVER, HAIRLINE } from "./bench-ui";
import { svgToPng, svgToString } from "./chart-export";
import { useFamilyColors } from "./family-colors";
import { DetailRow, SettingsList } from "./run-preview";
import { StatStrip, StatTile } from "./stat-tile";

const CHART_KIND_LABEL: Record<ChartKind, string> = {
  bars: "Throughput",
  runs: "Run by run",
  depth: "By depth",
};

function ResultsTable({
  rows,
  vram,
  served,
}: {
  rows: AggRow[];
  vram: Record<string, number>;
  served: Record<string, string>;
}): ReactElement {
  const colors = useFamilyColors();
  const showVram = Object.keys(vram).length > 0;
  const { context, notes } = sharedContext(served);
  const showServed = rows.some((r) => notes[r.label]);
  const showAccepted = rows.some((r) => r.acceptRate !== null);
  return (
    <ScrollX>
      <table className="w-full border-collapse text-ui-12">
        <thead>
          <tr className="text-left text-ui-11 text-muted-foreground [&>th]:whitespace-nowrap [&>th]:px-2 [&>th]:pb-2 [&>th]:font-normal [&>th:first-child]:pl-5 [&>th:last-child]:pr-5">
            <th>Setting</th>
            {showServed && <th>Ran with{context && ` ${context}`}</th>}
            <th className="text-right">tok/s</th>
            <th className="text-right">Range</th>
            <th className="text-right">vs baseline</th>
            <th className="text-right">First token</th>
            <th className="text-right">Load</th>
            {showVram && <th className="text-right">VRAM</th>}
            {showAccepted && <th className="text-right">Accepted</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.label}
              className={cn(
                "border-t tabular-nums transition-colors hover:bg-muted/40 [&>td]:whitespace-nowrap [&>td]:px-2 [&>td]:py-2.5 [&>td:first-child]:pl-5 [&>td:last-child]:pr-5",
                HAIRLINE,
              )}
            >
              <td className="text-foreground">
                <span className="flex items-center gap-2" title={r.draftNote || undefined}>
                  <span
                    className="size-2 shrink-0 rounded-[2px]"
                    style={{ background: colors[r.family] }}
                    aria-hidden={true}
                  />
                  {r.label}
                  {r.clientOnly && (
                    <span className="text-ui-11 text-muted-foreground">
                      client-timed
                    </span>
                  )}
                </span>
              </td>
              {showServed && (
                <td className="text-muted-foreground">
                  {notes[r.label] || "–"}
                </td>
              )}
              <td className="text-right font-semibold text-foreground">
                {rateNumber(r.mean)}
              </td>
              <td className="text-right text-muted-foreground">
                {r.n > 1 ? `${r.min.toFixed(1)}–${r.max.toFixed(1)}` : "–"}
              </td>
              <td
                className={cn(
                  "text-right",
                  r.pct !== null && r.pct > 0 && !r.tie
                    ? "text-foreground"
                    : "text-muted-foreground",
                )}
              >
                {vsBaselineText(r) || "–"}
              </td>
              <td className="text-right text-muted-foreground">
                {fmtMs(r.ttftMs) || "–"}
              </td>
              <td className="text-right text-muted-foreground">
                {fmtMs(r.loadMs) || "–"}
              </td>
              {showVram && (
                <td className="text-right text-muted-foreground">
                  {vram[r.label] !== undefined ? `${vram[r.label]} GB` : "–"}
                </td>
              )}
              {showAccepted && (
                <td
                  className="text-right text-muted-foreground"
                  title={acceptText(r) || undefined}
                >
                  {r.acceptRate === null
                    ? "–"
                    : `${Math.round(r.acceptRate * 100)}%`}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollX>
  );
}

const TOP_ROWS = 8;

function visibleRows(rows: AggRow[], expanded: boolean): AggRow[] {
  if (expanded || rows.length <= TOP_ROWS + 1) return rows;
  const base = rows.find((r) => r.isBaseline);
  const rest = rows.filter((r) => !r.isBaseline).slice(0, TOP_ROWS);
  return base ? [...rest, base].sort((a, b) => b.mean - a.mean) : rest;
}

/** A caveat on the numbers, short on the chart card and explained on click. */
function NoteChip({
  label,
  title,
  children,
}: {
  label: string;
  title: string;
  children: ReactNode;
}): ReactElement {
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          className="inline-flex h-7 items-center gap-1.5 rounded-full bg-amber-500/12 px-2.5 text-ui-11p5 font-medium text-amber-800 transition-colors hover:bg-amber-500/20 dark:text-amber-300"
        >
          <span
            className="size-1.5 rounded-full bg-amber-500"
            aria-hidden={true}
          />
          {label}
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-96 max-w-[90vw] text-ui-12">
        <p className="mb-1 font-medium text-foreground">{title}</p>
        <div className="leading-relaxed text-muted-foreground">{children}</div>
      </PopoverContent>
    </Popover>
  );
}

function ReasonList({
  rows,
}: {
  rows: { label: string; reason?: string | null }[];
}): ReactElement {
  return (
    <ul className="flex flex-col gap-1">
      {groupReasons(rows).map(({ labels, reason }) => (
        <li key={reason}>
          <span className="text-foreground">{labels.join(", ")}</span>
          {reason && `: ${reason}`}
        </li>
      ))}
    </ul>
  );
}

/** fmtRate without its unit, which the tile sets smaller beside it. */
const rateNumber = (x: number) => fmtRate(x).replace(" tok/s", "");

/** A queued row says nothing: its empty place in the chart is enough. */
const LIVE_STATUS: Partial<Record<VariantState, string>> = {
  queued: "",
  loading: "Loading…",
  running: "Measuring…",
};

export function RunResults({
  run,
  live = false,
  when,
  note,
  onLatest,
  children,
}: {
  run: BenchRun;
  live?: boolean;
  /** How long ago it ran; left out while it runs. */
  when?: string;
  /** Said after the run's own details, such as that the setup has moved on since. */
  note?: string | null;
  onLatest?: (() => void) | null;
  /** Between the heading and the numbers: Auto-tune's verdict. */
  children?: ReactNode;
}): ReactElement {
  const [view, setView] = useState<ChartKind | "table">("bars");
  const [expanded, setExpanded] = useState(false);
  const exportRef = useRef<SVGSVGElement | null>(null);
  const rows = useMemo(
    () => aggregate(run.results, run.config.variants, run.config.baseline),
    [run],
  );
  const series = useMemo(
    () => runSeries(run.results, run.config.variants),
    [run],
  );
  const depth = useMemo(
    () => depthSeries(rows, run.config.variants),
    [rows, run],
  );
  // Only a row that ran every rep can win; a partial one stays in the chart, unranked.
  const done = new Set(
    run.outcomes.filter((o) => o.state === "done").map((o) => o.label),
  );
  const ranked = rows.filter((r) => done.has(r.label));
  const hl = highlights(ranked, run.config);
  const idleNote = ngramIdleNote(run, rows);
  const ramping = rampingRows(rows);
  const skipped = run.outcomes.filter(
    (o) => (o.state === "skipped" || o.state === "error") && o.reason,
  );
  const kinds: ChartKind[] = depth.length
    ? ["bars", "runs", "depth"]
    : ["bars", "runs"];
  const title = `${SWEEP_TITLE[run.config.sweep]} · ${modelShort(run.model) || "reading the model"}`;
  const footer = footerLines(run);
  const fileBase =
    `${run.config.sweep}-${modelShort(run.model) || "model"}-${new Date(run.createdAt).toISOString().slice(0, 10)}`.replace(
      /[^\w.-]+/g,
      "_",
    );

  // In a live run the queue is the chart: rows still to come sit under the measured ones.
  const measured = new Set(rows.map((r) => r.label));
  const pending: PendingRow[] = live
    ? run.outcomes
        .filter((o) => o.state in LIVE_STATUS && !measured.has(o.label))
        .map((o) => {
          const v = run.config.variants.find((x) => x.label === o.label);
          return {
            label: o.label,
            family: v ? familyOf(v.load) : "other",
            status: LIVE_STATUS[o.state] ?? "",
            active: o.state !== "queued",
          };
        })
    : [];
  const save = async (content: string | Blob, name: string, mime: string) => {
    try {
      await downloadFile(content, name, mime);
    } catch (err) {
      if (!(err instanceof DownloadCancelledError))
        toast.error("Could not save the file", {
          description: err instanceof Error ? err.message : String(err),
        });
    }
  };

  const exportMenu = (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <Button
          variant="ghost"
          size="sm"
          className="gap-1.5 text-muted-foreground hover:text-foreground"
        >
          <HugeiconsIcon
            icon={Download04Icon}
            strokeWidth={1.75}
            className="size-3.5"
          />
          Export
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem
          onSelect={async () => {
            if (await copyToClipboard(toMarkdown(run, rows)))
              toast.success("Copied as a markdown table");
          }}
        >
          Copy as markdown
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={() =>
            void save(toCsv(run), `${fileBase}.csv`, "text/csv")
          }
        >
          Save CSV
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={() =>
            exportRef.current &&
            void save(
              svgToString(exportRef.current),
              `${fileBase}.svg`,
              "image/svg+xml",
            )
          }
        >
          Save chart as SVG
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={async () => {
            if (!exportRef.current) return;
            try {
              await save(
                await svgToPng(exportRef.current),
                `${fileBase}.png`,
                "image/png",
              );
            } catch (err) {
              toast.error("Could not render the PNG", {
                description:
                  err instanceof Error ? err.message : String(err),
              });
            }
          }}
        >
          Save chart as PNG
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
  const heading = (
    <ResultsHeading
      title={SWEEP_TITLE[run.config.sweep]}
      meta={
        <>
          <span title={run.model}>
            {[
              modelShort(run.model) || "Reading the model",
              run.ggufVariant,
              run.meta.gpu,
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
          {when && (
            <span title={new Date(run.createdAt).toLocaleString()}>
              {" · "}
              {when}
            </span>
          )}
          {note && ` · ${note}`}
        </>
      }
    >
      {onLatest && (
        <Button
          variant="ghost"
          size="sm"
          onClick={onLatest}
          className="text-muted-foreground hover:text-foreground"
        >
          Back to the latest
        </Button>
      )}
      {!live && (
        <Popover>
          <PopoverTrigger asChild={true}>
            <Button
              variant="ghost"
              size="sm"
              className="gap-1.5 text-muted-foreground hover:text-foreground"
            >
              <HugeiconsIcon
                icon={InformationCircleIcon}
                strokeWidth={1.75}
                className="size-3.5"
              />
              Details
            </Button>
          </PopoverTrigger>
          <PopoverContent
            align="end"
            className={cn(DETAILS_POPOVER, "w-96 max-w-[90vw]")}
          >
            <div className="flex flex-col gap-1">
              {runDetails(run).map((d) => (
                <DetailRow key={d.label} {...d} />
              ))}
            </div>
            {outsideNote(run) && (
              <p className="text-xs leading-relaxed text-muted-foreground">
                {outsideNote(run)}.
              </p>
            )}
            {run.base && run.base.length > 0 && (
              <div className={cn("border-t pt-3", HAIRLINE)}>
                <p className="mb-2 text-xs font-semibold">
                  From chat's settings
                </p>
                <SettingsList
                  settings={run.base}
                  variants={run.config.variants}
                />
              </div>
            )}
          </PopoverContent>
        </Popover>
      )}
      {!live && rows.length > 0 && exportMenu}
    </ResultsHeading>
  );

  if (rows.length === 0 && !live) {
    return (
      <div className="flex flex-col gap-4">
        {heading}
        {skipped.length > 0 ? (
          <section
            className={cn(
              BENCH_CARD,
              "flex flex-col gap-2 p-5 text-ui-12p5 leading-relaxed text-muted-foreground",
            )}
          >
            <p className="font-medium text-foreground">
              Nothing was measured in this run
            </p>
            <ReasonList rows={skipped} />
          </section>
        ) : (
          <EmptyPanel
            icon={ChartAverageIcon}
            title="Nothing was measured in this run"
            body="It was stopped before the first row finished."
          />
        )}
      </div>
    );
  }

  const views: (ChartKind | "table")[] = live ? kinds : [...kinds, "table"];
  const shownView = views.includes(view) ? view : "bars";
  const viewOptions = views.map((k) => ({
    value: k,
    label: k === "table" ? "Table" : CHART_KIND_LABEL[k],
  })) as unknown as readonly [
    SegmentedTabOption<ChartKind | "table">,
    SegmentedTabOption<ChartKind | "table">,
    ...SegmentedTabOption<ChartKind | "table">[],
  ];
  const isTable = shownView === "table";
  const chartKind: ChartKind = shownView === "table" ? "bars" : shownView;
  // Live rows keep queue order, so bars never jump as a faster one lands; the ranking waits for the end.
  const order = new Map(run.config.variants.map((v, i) => [v.label, i]));
  const top = live
    ? [...rows].sort(
        (a, b) => (order.get(a.label) ?? 0) - (order.get(b.label) ?? 0),
      )
    : visibleRows(rows, expanded);

  // The card above already names Auto-tune's pick, which can be a simpler setting than the fastest.
  const tune = run.config.sweep === "tune";
  const measuredCount = ranked.length;
  const tie = ranked.find((r) => !r.isBaseline)?.tie;

  return (
    <div className="flex flex-col gap-4">
      {heading}
      {children}
      <StatStrip>
        <StatTile
          label={
            tune ? "Speed" : live ? "Best so far" : "Best"
          }
          value={hl.best ? rateNumber(hl.best.mean) : "–"}
          unit={hl.best ? "tok/s" : undefined}
          detail={
            !hl.best
              ? "Waiting on the first row"
              : tune
                ? hl.best.n > 1
                  ? `${rateNumber(hl.best.min)}–${rateNumber(hl.best.max)} from run to run`
                  : "One measured run"
                : hl.tiedWith
                  ? `${hl.best.label}, tied for first`
                  : hl.best.label
          }
          detailTitle={
            hl.tiedWith && !tune
              ? `Ties ${inSentence(hl.tiedWith.label)} (${fmtRate(hl.tiedWith.mean)}), a simpler setting`
              : hl.best?.label
          }
        />
        <StatTile
          label={live ? "Speedup so far" : "Speedup"}
          value={
            hl.speedup === null
              ? "–"
              : tie
                ? "Even"
                : hl.speedup < 1
                  ? "None"
                  : `${hl.speedup.toFixed(hl.speedup >= 10 ? 0 : 2)}×`
          }
          detail={
            !hl.baseline
              ? "Set a baseline to compare against"
              : hl.best?.isBaseline || (hl.speedup !== null && hl.speedup < 1 && !tie)
                ? `Nothing beat ${inSentence(hl.baseline.label)}`
                : tie
                  ? `Within the noise of ${inSentence(hl.baseline.label)}`
                  : `Over ${inSentence(hl.baseline.label)} at ${fmtRate(hl.baseline.mean)}`
          }
          detailTitle={
            hl.baseline
              ? `${hl.baseline.label}: ${fmtRate(hl.baseline.mean)}`
              : undefined
          }
        />
        <StatTile
          label="Rows measured"
          value={measuredCount}
          unit={`of ${run.config.variants.length}`}
          detail={
            skipped.length > 0 ? (
              <Popover>
                <PopoverTrigger asChild={true}>
                  <button
                    type="button"
                    className="text-left underline decoration-dotted underline-offset-2 transition-colors hover:text-foreground"
                  >
                    {skipped.length} skipped, see why
                  </button>
                </PopoverTrigger>
                <PopoverContent
                  align="end"
                  className="w-96 max-w-[90vw] text-ui-12 leading-relaxed text-muted-foreground"
                >
                  <ReasonList rows={skipped} />
                </PopoverContent>
              </Popover>
            ) : (
              `${run.config.repetitions} run${run.config.repetitions === 1 ? "" : "s"} each`
            )
          }
        />
      </StatStrip>

      <section
        className={cn(BENCH_CARD, "@container/chart flex min-w-0 flex-col gap-4 py-5")}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 px-5">
          <Tabs
            value={shownView}
            onValueChange={(v) => setView(v as ChartKind | "table")}
            className="contents"
          >
            <SegmentedTabsList
              value={shownView}
              options={viewOptions}
              ariaLabel="Chart view"
              size="compact"
              className="w-full @lg/chart:w-auto @lg/chart:[&>*]:flex-none @lg/chart:[&>*]:px-4"
            />
          </Tabs>
          <div className="flex items-center gap-2 empty:hidden">
            {ramping.length > 0 && (
              <NoteChip
                label={`${ramping.length} still speeding up`}
                title="Some settings kept speeding up from run to run"
              >
                {ramping.map((r) => r.label).join(", ")} ran more than 1.5×
                faster by the end than on the first measured run. That is ngram
                drafting recognising text it has already seen. Real chats rarely
                repeat like that, so trust the first run (
                {ramping.map((r) => fmtRate(r.first ?? 0)).join(", ")}) more
                than the average.
                {!run.config.rotatePrompts &&
                  " Turning on Rotate prompts makes this much smaller."}
              </NoteChip>
            )}
            {idleNote && (
              <NoteChip label="Ngram idle" title="Why Ngram shows no gain">
                {idleNote}
              </NoteChip>
            )}
          </div>
        </div>

        {isTable ? (
          <ResultsTable
            rows={rows}
            vram={Object.fromEntries(
              run.outcomes.flatMap((o) =>
                typeof o.served?.vram_used_gb === "number"
                  ? [[o.label, o.served.vram_used_gb]]
                  : [],
              ),
            )}
            served={Object.fromEntries(
              run.outcomes.map((o) => [o.label, servedNote(o.served)]),
            )}
          />
        ) : (
          <div className="px-5">
            <BenchChart
              kind={chartKind}
              rows={chartKind === "bars" ? top : rows}
              series={series}
              depth={depth}
              title={title}
              subtitle={headline(ranked)}
              footer={footer}
              pending={chartKind === "bars" ? pending : []}
              picked={tune && !live ? (hl.best?.label ?? null) : null}
              bare={true}
            />
          </div>
        )}
        {!isTable &&
          !live &&
          chartKind === "bars" &&
          rows.length > TOP_ROWS + 1 && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setExpanded((v) => !v)}
              className="mx-auto gap-1.5 text-muted-foreground hover:text-foreground"
            >
              {expanded
                ? `Show the top ${TOP_ROWS}`
                : `Show all ${rows.length} settings`}
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                className={cn(
                  "size-3.5 transition-transform",
                  expanded && "rotate-180",
                )}
              />
            </Button>
          )}
        {/* Exports carry every row plus the title and fine print the screen leaves off. */}
        {!live && (
          <div className="hidden" aria-hidden={true}>
            <BenchChart
              kind={chartKind}
              rows={rows}
              series={series}
              depth={depth}
              title={title}
              subtitle={headline(ranked)}
              footer={footer}
              picked={tune ? (hl.best?.label ?? null) : null}
              svgRef={exportRef}
            />
          </div>
        )}
      </section>
    </div>
  );
}
