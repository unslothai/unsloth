// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Scores at a glance: the latest run of each model on each task, as bars on one 0-100 scale,
// so two models on the same benchmark read side by side. The full list stays in history.

import { BarChart } from "@/features/benchmarks/components/bar-chart";
import { ResultsHeading } from "@/features/benchmarks/components/bench-parts";
import { BENCH_CARD } from "@/features/benchmarks/components/bench-ui";
import {
  StatStrip,
  StatTile,
} from "@/features/benchmarks/components/stat-tile";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  Fragment,
  type ReactElement,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type BenchmarkRunSummary,
  listBenchmarkRuns,
} from "../api/benchmark-api";
import { useModelPalette } from "../lib/model-colors";
import { fmtScore, latestScores, scoreboardGroups } from "../lib/score-bars";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";
import { ChartSaveMenu } from "./chart-save-menu";

const pct = (n: number) => `${(n * 100).toFixed(1)}%`;

export function EvalScoreboard(): ReactElement | null {
  const t = useT();
  const palette = useModelPalette();
  const running = useBenchmarkRuntimeStore(
    (s) => s.phase === "running" || s.phase === "starting",
  );
  const runsVersion = useBenchmarkRuntimeStore((s) => s.runsVersion);
  const [runs, setRuns] = useState<BenchmarkRunSummary[]>([]);
  const exportRef = useRef<SVGSVGElement | null>(null);

  // On mount (even mid-run, e.g. after a reload), when a run ends and when runs are deleted.
  useEffect(() => {
    let cancelled = false;
    void listBenchmarkRuns()
      .then((d) => {
        if (!cancelled) setRuns(d.runs);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [running, runsVersion]);

  const { groups, models, labels, best } = useMemo(
    () => latestScores(runs, palette.length),
    [runs, palette.length],
  );
  const bars = useMemo(
    () =>
      scoreboardGroups(
        groups,
        (model) => palette[models.indexOf(model)] ?? palette[0],
      ),
    [groups, models, palette],
  );

  if (groups.length === 0) return null;
  const chart = {
    groups: bars,
    max: 100,
    format: fmtScore,
    axisLabel: t("benchmark.chart.scoreAxis"),
    title: t("benchmark.chart.scoresTitle"),
  };

  return (
    <div className="flex flex-col gap-4">
      <ResultsHeading
        title={t("benchmark.scoreboard.scores")}
        meta={t("benchmark.scoreboard.latestRunEach")}
      >
        <ChartSaveMenu svgRef={exportRef} fileBase="evals-scores" />
      </ResultsHeading>
      <StatStrip>
        <StatTile
          label={t("benchmark.scoreboard.bestScore")}
          value={best ? pct(best.score) : "–"}
          detail={best ? `${best.run.task} · ${best.label}` : undefined}
          detailTitle={best ? `${best.run.task} · ${best.label}` : undefined}
        />
        <StatTile
          label={t("benchmark.scoreboard.benchmarks")}
          value={groups.length}
          detail={groups.map((g) => g.task).join(", ")}
          detailTitle={groups.map((g) => g.task).join(", ")}
        />
        <StatTile
          label={t("benchmark.scoreboard.models")}
          value={models.length}
          // A name wraps whole, never between the model and its quant.
          detail={models.map((m, i) => (
            <Fragment key={m}>
              {i > 0 && " "}
              <span className="inline-block max-w-full truncate align-bottom">
                {labels.get(m) ?? m}
                {i < models.length - 1 && ","}
              </span>
            </Fragment>
          ))}
          detailTitle={models.map((m) => labels.get(m) ?? m).join(", ")}
        />
      </StatStrip>

      <section className={cn(BENCH_CARD, "min-w-0 p-5")}>
        <BarChart {...chart} bare={true} />
        {/* Exports carry the title the screen leaves off. */}
        <div className="hidden" aria-hidden={true}>
          <BarChart {...chart} bare={false} svgRef={exportRef} />
        </div>
      </section>
    </div>
  );
}
