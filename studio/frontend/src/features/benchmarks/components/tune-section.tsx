// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Auto-tune's verdict: the setting it picked, and the button that hands it to chat.

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo } from "react";
import {
  type BenchRun,
  aggregate,
  familyOf,
  fmtRate,
  ranToEnd,
  tuneVerdict,
} from "../lib/bench-math";
import { useBenchmarksStore } from "../stores/benchmarks-store";
import { BENCH_CARD, HAIRLINE } from "./bench-ui";
import { useFamilyColors } from "./family-colors";

export function TuneVerdictCard({
  run,
}: {
  run: BenchRun;
}): ReactElement | null {
  const applying = useBenchmarksStore((s) => s.applying);
  const applyToChat = useBenchmarksStore((s) => s.applyToChat);
  const live = useBenchmarksStore((s) => s.live);
  const colors = useFamilyColors();
  const verdict = useMemo(() => {
    // A row that errored on a later rep still has a sample in aggregate, so drop it here.
    const done = new Set(
      run.outcomes.filter((o) => o.state === "done").map((o) => o.label),
    );
    return tuneVerdict(
      aggregate(run.results, run.config.variants, null).filter((r) =>
        done.has(r.label),
      ),
      run.config.variants,
    );
  }, [run]);
  if (!verdict) return null;
  const variant = run.config.variants.find(
    (v) => v.label === verdict.pick.label,
  );
  const color = colors[variant ? familyOf(variant.load) : "other"];
  // A cancelled run gets a finishedAt too, so check that every row reached an end.
  const finished = run.finishedAt !== null && ranToEnd(run);
  const busy = applying === run.id;
  const args = variant?.load.llama_extra_args ?? [];

  return (
    <section className={cn(BENCH_CARD, "flex flex-col gap-4 p-5")}>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex min-w-0 flex-1 basis-72 flex-col gap-1">
          <span className="text-ui-12 text-muted-foreground">
            {finished ? "Auto-tune picked" : "Leading so far"}
          </span>
          <span className="flex items-center gap-2.5 font-heading text-ui-21 font-semibold leading-tight tracking-[-0.02em] text-foreground">
            <span
              className="size-2.5 shrink-0 rounded-[3px]"
              style={{ background: color }}
              aria-hidden={true}
            />
            {verdict.pick.label}
          </span>
          <span className="text-ui-12p5 text-muted-foreground">
            <span className="font-semibold tabular-nums text-foreground">
              {fmtRate(verdict.pick.mean)}
            </span>
            {verdict.gain !== null && verdict.off && (
              <>
                {" "}
                · {verdict.gain >= 0 ? "+" : ""}
                {Math.round(verdict.gain)}% over speculation off (
                {fmtRate(verdict.off.mean)})
              </>
            )}
            {verdict.fastest && (
              <>
                {" "}
                · {verdict.fastest.label} was {fmtRate(verdict.fastest.mean)},
                inside the noise, so the simpler setting wins
              </>
            )}
          </span>
        </div>
        <Button
          onClick={() => void applyToChat(run)}
          disabled={!finished || busy || Boolean(live)}
          className={cn("gap-2 px-4", busy && "opacity-80")}
        >
          <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-4" />
          {busy ? "Reloading chat…" : "Apply to chat"}
        </Button>
      </div>
      {args.length > 0 && (
        <p
          className={cn(
            "-mx-5 truncate border-t px-5 pt-4 text-ui-12 text-muted-foreground",
            HAIRLINE,
          )}
          title={args.join(" ")}
        >
          Extra arguments{" "}
          <code className="font-mono text-ui-11p5 text-foreground/90">
            {args.join(" ")}
          </code>
        </p>
      )}
    </section>
  );
}
