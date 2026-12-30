// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable no-restricted-imports -- keeps the media pages split */
import { formatDownloadBytes } from "@/features/hub/download-manager/required-assets";
import type { DiffusionDownloadPlan } from "@/features/images/api";
import {
  type PickedEngine,
  otherEnginePlan,
} from "@/features/images/lib/engine-choice";
import {
  type DownloadOffer,
  noteForSize,
  offerTitle,
} from "@/features/media-catalog/download-offers";
import type { diffusionStagingEntries } from "@/lib/diffusion-pipeline-load-target";
import type { OfferKind } from "@/lib/media-offers";
import { cn } from "@/lib/utils";
import { type ReactNode, useEffect, useId, useRef, useState } from "react";

export interface OfferPlan {
  plan: DiffusionDownloadPlan;
  entries: ReturnType<typeof diffusionStagingEntries>;
  /** The build the plan is for, a GGUF with its file. */
  offer?: DownloadOffer;
}

export interface DownloadOffersRequest {
  offers: readonly DownloadOffer[];
  /** The build that was asked for; its plan is known. */
  picked: OfferKind;
  planOf: (offer: DownloadOffer, engine?: PickedEngine) => Promise<OfferPlan>;
}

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
  /** After the sentence, with a control of its own. */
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
const ENGINE_WAIT_MS = 60_000;

/** Null when a file does not tell its size. */
export function planSize({ entries }: Pick<OfferPlan, "entries">): string | null {
  if (entries.length === 0 || entries.some((entry) => !(entry.bytes > 0))) return null;
  return formatDownloadBytes(entries.reduce((sum, entry) => sum + entry.bytes, 0));
}

const refused = ({ plan }: OfferPlan) => Boolean(plan.incompatible_reason || plan.plan_failed);

type Answers = Partial<Record<OfferKind | "other_engine", OfferPlan | null>>;

/** Plans every offer once the window is open; a GGUF for the other engine too. */
export function useDownloadOffers(request: DownloadOffersRequest | null, known: OfferPlan) {
  const [answers, setAnswers] = useState<Answers>(() => (request ? { [request.picked]: known } : {}));
  const needsCard = request?.offers.some((o) => o.needsCard) === true;
  const [kind, setKind] = useState<OfferKind | null>(needsCard ? null : (request?.picked ?? null));
  const [otherEngine, setOtherEngine] = useState(false);
  const start = useRef({ request, known });
  useEffect(() => {
    const { request, known } = start.current;
    if (!request) return;
    let live = true;
    const keep = (of: keyof Answers, answer: OfferPlan | null) => {
      if (live) setAnswers((all) => ({ ...all, [of]: answer }));
    };
    for (const offer of request.offers) {
      const planned =
        offer.kind === request.picked
          ? Promise.resolve(known)
          : request.planOf(offer).catch(() => null);
      void planned.then(async (answer) => {
        keep(offer.kind, answer);
        if (offer.kind !== "gguf" || !answer || refused(answer)) return;
        keep(
          "other_engine",
          await otherEnginePlan(
            answer.plan.engine,
            (engine) => request.planOf(answer.offer ?? offer, engine),
            ENGINE_WAIT_MS,
          ),
        );
      });
    }
    return () => {
      live = false;
    };
  }, []);
  const offer = request?.offers.find((o) => o.kind === kind) ?? null;
  const other = offer?.kind === "gguf" && otherEngine ? answers.other_engine : null;
  const plan = other ?? (kind ? answers[kind] : null) ?? null;
  return {
    answers,
    kind,
    setKind,
    otherEngine: Boolean(other),
    setOtherEngine,
    offer: plan?.offer ?? offer,
    plan,
  };
}

export function DownloadOffers({
  offers,
  state: { answers, kind, setKind, otherEngine, setOtherEngine },
}: {
  offers: readonly DownloadOffer[];
  state: ReturnType<typeof useDownloadOffers>;
}) {
  const radioName = useId();
  const bytesOf = (answer?: OfferPlan | null) =>
    answer ? answer.entries.reduce((sum, entry) => sum + entry.bytes, 0) : 0;
  const otherBuilds = offers.flatMap(({ kind }) => (kind === "gguf" ? [] : bytesOf(answers[kind]) || []));
  return (
    <fieldset className="grid min-w-0 gap-2.5">
      <legend className="sr-only">Files to download</legend>
      {offers.map((offer) => {
        const auto = answers[offer.kind];
        const other = offer.kind === "gguf" ? answers.other_engine : null;
        const shown = other && otherEngine ? other : auto;
        const link = other && (otherEngine ? auto : other);
        const reason = shown?.plan.incompatible_reason;
        const smaller = offer.kind !== "gguf" || otherBuilds.every((bytes) => bytesOf(shown) < bytes);
        const native = shown?.plan.engine === "sd_cpp" && !offer.needsCard;
        return (
          <RadioOption
            key={offer.kind}
            name={radioName}
            checked={kind === offer.kind}
            onSelect={() => setKind(offer.kind)}
            title={offerTitle(shown?.offer ?? offer)}
            badge={offer.best && !reason ? "Best for this PC" : null}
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
            {reason ?? (native ? "Runs with the native engine (sd.cpp)." : noteForSize(offer.note, smaller))}
          </RadioOption>
        );
      })}
    </fieldset>
  );
}
