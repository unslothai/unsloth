// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LoadRequestError } from "@/lib/multi-model-refusal";
import { isUnifiedMemoryLoadRefusal } from "@/lib/unified-memory-load-refusal";
import type { DownloadOffersRequest, OfferPlan } from "./offer-plans";

const NEEDS_PYTORCH = "needs_pytorch";
/** Too little RAM to load it here; "Download only" still fetches it. Mirrors diffusion_memory.HOST_RAM_REFUSAL_CODE. */
export const HOST_RAM_REFUSAL = "host-ram";

export const refused = ({ plan }: OfferPlan) => Boolean(plan.incompatible_reason || plan.plan_failed);

/** The server refuses a build that this PC cannot run with a 409 that says why. Null for every other error. */
export function refusalOf(error: unknown): OfferPlan | null {
  if (!(error instanceof LoadRequestError) || error.status !== 409 || isUnifiedMemoryLoadRefusal({ failure: error }))
    return null;
  return { plan: { entries: [], total_bytes: 0, incompatible_reason: error.message }, entries: [] };
}

/** "Load anyway" and the full install repair their refusals themselves. */
const hasItsOwnRemedy = ({ incompatible_code: code }: OfferPlan["plan"]) =>
  code === NEEDS_PYTORCH || isUnifiedMemoryLoadRefusal({ code });

/** The window for a build that this PC refuses: the best build that runs is picked, the refused one says why.
 * Null when no build runs. */
export async function offersInstead(
  refusedBuild: OfferPlan,
  request: DownloadOffersRequest | null,
): Promise<{ known: OfferPlan; offers: DownloadOffersRequest } | null> {
  if (!request || !refused(refusedBuild) || hasItsOwnRemedy(refusedBuild.plan)) return null;
  const asked = request.picked;
  for (const offer of request.offers) {
    if (offer.kind === asked) continue;
    const known = await request.planOf(offer).catch(() => null);
    if (!known || refused(known)) continue;
    const planOf: DownloadOffersRequest["planOf"] = (next, engine) =>
      next.kind === asked ? Promise.resolve(refusedBuild) : request.planOf(next, engine);
    // A GGUF gets its file name with its plan, and the window hands on the offer of its list.
    const offers = request.offers.map((o) => (o === offer ? (known.offer ?? o) : o));
    return { known, offers: { ...request, offers, picked: offer.kind, planOf } };
  }
  return null;
}
