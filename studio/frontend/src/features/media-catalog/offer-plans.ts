// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";
import type { diffusionStagingEntries } from "@/lib/diffusion-pipeline-load-target";
import type { OfferKind } from "@/lib/media-offers";
import { formatDownloadBytes } from "../hub/download-manager/required-assets";
import type { DiffusionDownloadPlan } from "../images/api";
import { type PickedEngine, nativeLeads, otherEnginePlan, pickedEngine } from "../images/lib/engine-choice";
import type { DownloadOffer } from "./download-offers";

export type { PickedEngine };

export interface OfferPlan {
  plan: DiffusionDownloadPlan;
  entries: ReturnType<typeof diffusionStagingEntries>;
  offer?: DownloadOffer;
}

export interface DownloadOffersRequest {
  offers: readonly DownloadOffer[];
  /** The build that was asked for; its plan is known. */
  picked: OfferKind;
  planOf: (offer: DownloadOffer, engine?: PickedEngine) => Promise<OfferPlan>;
}

const ENGINE_WAIT_MS = 60_000;

/** Null when a file does not tell its size. */
export function planSize({ entries }: Pick<OfferPlan, "entries">): string | null {
  if (entries.length === 0 || entries.some((entry) => !(entry.bytes > 0))) return null;
  return formatDownloadBytes(entries.reduce((sum, entry) => sum + entry.bytes, 0));
}

export const refused = ({ plan }: OfferPlan) => Boolean(plan.incompatible_reason || plan.plan_failed);

type Answers = Partial<Record<OfferKind | "other_engine", OfferPlan | null>>;

/** Plans every offer once the window is open; a GGUF for the other engine too. */
export function useOfferPlans(request: DownloadOffersRequest | null, known: OfferPlan) {
  const [answers, setAnswers] = useState<Answers>(() => (request ? { [request.picked]: known } : {}));
  const needsCard = request?.offers.some((o) => o.needsCard) === true;
  const [kind, setKind] = useState<OfferKind | null>(needsCard ? null : (request?.picked ?? null));
  const [switched, setOtherEngine] = useState<boolean | null>(null);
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
  const gguf = answers.gguf?.offer ?? request?.offers.find((o) => o.kind === "gguf");
  const weigh = gguf?.weighEngines === true && !pickedEngine(gguf.repoId, gguf.filename);
  const otherEngine = switched ?? (weigh && nativeLeads(answers.gguf?.plan, answers.other_engine?.plan));
  // Its size and engine show once, when both plans are there.
  const weighing =
    weigh &&
    answers.other_engine === undefined &&
    answers.gguf?.plan.engine === "diffusers" &&
    !refused(answers.gguf);
  const shown: Answers = weighing ? { ...answers, gguf: undefined } : answers;
  const other = offer?.kind === "gguf" && otherEngine ? answers.other_engine : null;
  const answer = other ?? (kind ? shown[kind] : null) ?? null;
  // A row can be chosen while it is checked, and refused after.
  const plan = answer && !refused(answer) ? answer : null;
  return {
    answers: shown,
    kind,
    setKind,
    otherEngine,
    setOtherEngine,
    /** Set only when the engine Auto did not take was chosen. */
    engine:
      other || (offer?.weighEngines && plan?.plan.engine === "sd_cpp")
        ? (plan?.plan.engine as PickedEngine | undefined)
        : undefined,
    offer: plan?.offer ?? offer,
    plan,
  };
}
