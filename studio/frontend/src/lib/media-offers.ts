// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The builds of an image or video model: "full" is the 16-bit one. */
export type OfferKind = "fast_fp8" | "gguf" | "full";

export interface ModelOffers {
  /** Best for this PC first; empty when Studio cannot run the model here. */
  offers: readonly OfferKind[];
  /** A video model on a PC without a graphics card. */
  needsCard: boolean;
  /** Studio fetches the 16-bit model and runs it in 8 bits here. */
  fullIn8Bits: boolean;
  /** Both engines draw about as fast here, so the one that downloads far less starts. */
  weighEngines: boolean;
}

export type MediaOffers = Readonly<Record<string, ModelOffers>>;

const KINDS: readonly string[] = ["fast_fp8", "gguf", "full"];
const KEPT = 16;
const read = new Map<string, MediaOffers>();

/** Null when the server does not say it, or not yet. Equal input, same object. */
export function normalizeMediaOffers(raw: unknown): MediaOffers | null {
  if (!Array.isArray(raw)) return null;
  const text = JSON.stringify(raw);
  const known = read.get(text);
  if (known) return known;
  const offers: Record<string, ModelOffers> = {};
  for (const row of raw as { offers?: unknown; needs_card?: unknown; full_in_8_bits?: unknown; weigh_engines?: unknown; models?: unknown }[]) {
    if (!Array.isArray(row?.offers) || !Array.isArray(row.models)) continue;
    const model: ModelOffers = {
      offers: row.offers.filter((kind): kind is OfferKind => KINDS.includes(kind)),
      needsCard: row.needs_card === true,
      fullIn8Bits: row.full_in_8_bits === true,
      weighEngines: row.weigh_engines === true,
    };
    for (const id of row.models) if (typeof id === "string") offers[id.trim().toLowerCase()] = model;
  }
  const found = Object.keys(offers).length ? offers : null;
  if (read.size >= KEPT) read.clear();
  if (found) read.set(text, found);
  return found;
}

export function offersOf(
  all: MediaOffers | null | undefined,
  ...ids: readonly (string | null | undefined)[]
): ModelOffers | null {
  if (!all) return null;
  for (const id of ids) {
    const found = id ? all[id.trim().toLowerCase()] : undefined;
    if (found) return found;
  }
  return null;
}

interface ModelBuilds {
  canonicalId: string;
  artifacts: readonly { repoId: string; format: string }[];
}

/** One group can hold several models (HiDream I1 Full, Dev, Fast), each with its own offers; one GGUF repository can serve two of them. */
export function offersInGroup(all: MediaOffers | null | undefined, group: ModelBuilds, id: string): ModelOffers | null {
  const wanted = id.trim().toLowerCase();
  const shared = group.artifacts.some((a) => a.format === "gguf" && a.repoId.toLowerCase() === wanted);
  return offersOf(all, ...(shared ? [group.canonicalId, id] : [id, group.canonicalId]));
}

const KEY = "unsloth:media-offers";
type SlowRows = Readonly<Record<string, boolean>>;

interface PcAnswer {
  offers: MediaOffers | null;
  slowRows?: SlowRows;
}

let kept: (PcAnswer & { pc: string }) | null = null;

/** Studio measures the PC after its start; until then the last answer for the same PC keeps a list in its order and with its names. */
export function mediaAnswerOfPc(raw: unknown, slowRows: SlowRows | undefined, pc: string): PcAnswer {
  const now = normalizeMediaOffers(raw);
  if (now) {
    if (kept?.offers !== now || kept.pc !== pc || JSON.stringify(kept.slowRows) !== JSON.stringify(slowRows)) {
      kept = { pc, offers: now, slowRows };
      try {
        localStorage.setItem(KEY, JSON.stringify({ pc, raw, slowRows }));
      } catch {
        // storage may be blocked
      }
    }
    return kept;
  }
  if (!kept) {
    try {
      const stored = JSON.parse(localStorage.getItem(KEY) ?? "null");
      kept = { pc: String(stored?.pc), offers: normalizeMediaOffers(stored?.raw), slowRows: stored?.slowRows };
    } catch {
      kept = { pc: "", offers: null };
    }
  }
  return kept.pc === pc && kept.offers ? kept : { offers: null, slowRows };
}
