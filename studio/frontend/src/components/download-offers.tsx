// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  FAST_FP8,
  type DownloadOffer,
  type OfferPlan,
  type PickedEngine,
  bestOffer,
  noteForSize,
  offerRows,
  offerTitle,
  planSize,
  refused,
  type useOfferPlans,
} from "@/features/media-catalog";
import { cn } from "@/lib/utils";
import { type ReactNode, useId } from "react";

export function RadioOption({
  name,
  checked,
  onSelect,
  title,
  badge,
  detail,
  disabled,
  children,
  aside,
}: {
  name: string;
  checked: boolean;
  onSelect: () => void;
  title: string;
  badge?: string | null;
  detail: ReactNode;
  disabled?: boolean;
  children: ReactNode;
  aside?: ReactNode;
}) {
  const id = useId();
  return (
    <div
      className={cn(
        "rounded-2xl border border-border p-3.5 has-checked:border-primary has-checked:bg-primary/5 has-[input:focus-visible]:ring-2 has-[input:focus-visible]:ring-ring",
        disabled && "opacity-60",
      )}
    >
      <label className={cn("flex items-start gap-3", !disabled && "cursor-pointer")}>
        <input
          id={id}
          type="radio"
          name={name}
          className="mt-0.5 size-4 shrink-0 cursor-pointer appearance-none rounded-full border border-muted-foreground/60 outline-none checked:border-[5px] checked:border-primary disabled:cursor-default forced-colors:appearance-auto"
          checked={checked}
          disabled={disabled}
          onChange={onSelect}
        />
        <span className="flex min-w-0 flex-1 items-baseline justify-between gap-x-2 font-medium">
          <span className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-1">
            {title}
            {badge && (
              <span className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
                {badge}
              </span>
            )}
          </span>
          <span className="shrink-0 text-xs font-medium tabular-nums text-muted-foreground">
            {detail}
          </span>
        </span>
      </label>
      <p className="mt-1 pl-7 text-sm text-muted-foreground">
        <label htmlFor={id} className={disabled ? undefined : "cursor-pointer"}>
          {children}
        </label>{" "}
        {aside}
      </p>
    </div>
  );
}

const ENGINE_NAMES = { diffusers: "Diffusers", sd_cpp: "Native engine" } as const;

export function DownloadOffers({
  offers,
  state: { answers, kind, setKind, otherEngine, setOtherEngine },
}: {
  offers: readonly DownloadOffer[];
  state: ReturnType<typeof useOfferPlans>;
}) {
  const radioName = useId();
  const bytesOf = (answer?: OfferPlan | null) =>
    answer ? answer.entries.reduce((sum, entry) => sum + entry.bytes, 0) : 0;
  const otherBuilds = offers.flatMap(({ kind }) => (kind === "gguf" ? [] : bytesOf(answers[kind]) || []));
  const rows = offerRows(
    offers,
    ({ kind }) => {
      const answer = answers[kind];
      return answer?.entries.length ? JSON.stringify(answer.plan.entries.map(({ repo_id, files }) => [repo_id, files])) : null;
    },
    kind,
  );
  const best = bestOffer(offers, ({ kind }) => {
    const answer = answers[kind];
    return answer === null || (answer !== undefined && refused(answer));
  });
  return (
    <fieldset className="grid min-w-0 gap-2.5">
      <legend className="sr-only">Files to download</legend>
      {rows.map((offer) => {
        const auto = answers[offer.kind];
        const other = offer.kind === "gguf" ? answers.other_engine : null;
        const shown = other && otherEngine ? other : auto;
        const link = other && (otherEngine ? auto : other);
        const reason = shown?.plan.incompatible_reason;
        const smaller = offer.kind !== "gguf" || otherBuilds.every((bytes) => bytesOf(shown) < bytes);
        // Where 16-bit is not measured against INT8, Auto may still take our INT8 files.
        const eightBit = offer.kind === "full" && shown?.entries.some((entry) => entry.hostedDenoiser);
        const native = shown?.plan.engine === "sd_cpp" && !offer.needsCard;
        return (
          <RadioOption
            key={offer.kind}
            name={radioName}
            checked={kind === offer.kind}
            onSelect={() => setKind(offer.kind)}
            title={eightBit ? FAST_FP8 : offerTitle({ title: offer.title, quant: (shown?.offer ?? offer).quant })}
            badge={offer.kind === best?.kind ? "Best for this PC" : null}
            disabled={shown === null || (shown !== undefined && refused(shown))}
            detail={
              shown === undefined
                ? "Checking…"
                : shown && !refused(shown) && shown.entries.length === 0
                  ? "On this PC"
                  : ((shown && planSize(shown)) ?? "Size not known")
            }
            aside={
              link && (
                <button
                  type="button"
                  className="cursor-pointer rounded-sm underline underline-offset-2 hover:text-foreground"
                  onClick={() => {
                    setKind(offer.kind);
                    setOtherEngine(!otherEngine);
                  }}
                >
                  {ENGINE_NAMES[link.plan.engine as PickedEngine]}: {planSize(link) ?? "size not known"}
                </button>
              )
            }
          >
            {reason ?? (native ? "Runs with the native engine (sd.cpp)." : eightBit ? "The full model in 8 bits." : noteForSize(offer.note, smaller))}
          </RadioOption>
        );
      })}
    </fieldset>
  );
}
