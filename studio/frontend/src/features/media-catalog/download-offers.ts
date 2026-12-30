// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type MediaOffers, type OfferKind, offersOf } from "../../lib/media-offers.ts";
import {
  FAST_FP8,
  type HostClass,
  offerKindOf,
  slowRowSuffix,
} from "../model-picker/components/model-selector/host-artifact-policy.ts";
import {
  type CatalogGroup,
  type ModelArtifact,
  artifactForRepoId,
  listedGroupFor,
} from "../model-picker/components/model-selector/model-catalog.ts";
import type { SlowMediaRows } from "../../lib/slow-media-rows.ts";

/** One build of a model that Studio can download for this PC. */
export interface DownloadOffer {
  kind: OfferKind;
  repoId: string;
  loadKind: ModelArtifact["loadKind"];
  /** A single-file checkpoint, or the GGUF that was picked; a GGUF without one takes the file that leads its list. */
  filename?: string;
  /** Its name in the title. */
  quant?: string;
  /** Its name in the list of the repository. */
  variant?: string;
  title: string;
  note: string;
  best: boolean;
  /** A video model on a PC without a graphics card. */
  needsCard: boolean;
}

export interface DownloadOffersHost {
  hostClass: HostClass;
  mediaOffers?: MediaOffers | null;
  slowRows?: SlowMediaRows | null;
}

const SMALLER = "Smaller files.";
const SMALLER_BUT_SLOW = "Smaller files, usually slower on this card.";

/** Its sentence once the sizes are known: a large GGUF is no smaller download. */
export function noteForSize(note: string, smaller: boolean): string {
  return smaller ? note : note.replace(/^Smaller files/, "Larger files");
}

const TITLES: Record<OfferKind, string> = {
  fast_fp8: FAST_FP8,
  gguf: "GGUF",
  full: "Full model, 16-bit",
};

export function offerTitle({ title, quant }: Pick<DownloadOffer, "title" | "quant">): string {
  return quant ? `${title} (${quant})` : title;
}

/** An offer as the pick of its row in the model list. */
export function offerPickMeta({ kind, filename, quant, variant }: DownloadOffer) {
  const isGguf = kind === "gguf";
  return {
    source: "hub",
    isLora: false,
    isGguf,
    ...(isGguf && { ggufVariant: variant ?? quant, ggufFilename: filename }),
  } as const;
}

function noteOf(
  kind: OfferKind,
  artifact: ModelArtifact,
  group: CatalogGroup,
  { hostClass, slowRows }: DownloadOffersHost,
  needsCard: boolean,
  hasGguf: boolean,
): string {
  if (needsCard) return "Needs a graphics card. On this PC one clip takes several hours.";
  if (kind === "fast_fp8") return "The full model in 8 bits. The quickest on this card.";
  if (kind === "gguf") {
    return slowRowSuffix(artifact, hostClass, group.artifacts.length > 1, slowRows)
      ? SMALLER_BUT_SLOW
      : SMALLER;
  }
  if (hostClass === "cpu-only") {
    return `${hasGguf ? "" : "Studio has no GGUF for this model. "}It runs on the processor, which is slow.`;
  }
  return "The original weights. Needs the most memory.";
}

/** The builds of the model `id` belongs to, best for this PC first; empty when Studio does not know them. */
export function downloadOffersFor(
  id: string,
  catalog: CatalogGroup[],
  host: DownloadOffersHost,
): DownloadOffer[] {
  const group = listedGroupFor(id, catalog);
  if (!group || (group.scope !== "image" && group.scope !== "video")) return [];
  const model = offersOf(host.mediaOffers, group.canonicalId, id, ...group.artifacts.map((a) => a.repoId));
  if (!model) return [];
  const wanted = id.trim().toLowerCase();
  const listed = [...group.artifacts].sort(
    (a, b) => Number(b.repoId.toLowerCase() === wanted) - Number(a.repoId.toLowerCase() === wanted),
  );
  const pipeline = listed.find((a) => a.format === "bf16" && a.loadKind === "pipeline");
  const artifactFor = (kind: OfferKind) => {
    if (kind === "gguf") return listed.find((a) => a.format === "gguf");
    if (kind === "fast_fp8") return pipeline;
    const own = listed[0].repoId.toLowerCase() === wanted && listed[0].format === "bf16" ? listed[0] : null;
    return own ?? pipeline ?? listed.find((a) => a.format === "bf16");
  };
  return model.offers.flatMap((kind, i) => {
    const artifact = artifactFor(kind);
    if (!artifact) return [];
    return {
      kind,
      repoId: artifact.repoId,
      loadKind: artifact.loadKind,
      filename: artifact.filename,
      title: TITLES[kind],
      note: noteOf(kind, artifact, group, host, model.needsCard, model.offers.includes("gguf")),
      // The order of cards without INT8 is not measured, so their 16-bit model does not claim it.
      best: i === 0 && kind !== "full" && !model.needsCard,
      needsCard: model.needsCard,
    };
  });
}

export interface OfferPick {
  repoId: string;
  kind?: string;
  filename?: string;
  quant?: string | null;
  /** The precision set under Advanced: "none" is the 16-bit model. */
  precision?: string | null;
}

/** The offers of a download that was asked for and which of them it is, the best one when none was named; a GGUF Studio does not list is its own only offer. */
export function offersOfPick(
  pick: OfferPick,
  catalog: CatalogGroup[],
  host: DownloadOffersHost,
): { offers: DownloadOffer[]; picked: OfferKind } | null {
  const offers = downloadOffersFor(pick.repoId, catalog, host);
  if (pick.kind === undefined) return offers.length ? { offers, picked: offers[0].kind } : null;
  if (pick.kind !== "gguf") {
    const { precision } = pick;
    // Another precision is no offer of the list, nor is a bnb-4bit or FP8 checkpoint.
    if (precision && precision !== "auto" && precision !== "none") return null;
    const listed = artifactForRepoId(pick.repoId, catalog)?.artifact;
    const picked = listed && offerKindOf(listed, precision === "none" ? [] : offers.map((o) => o.kind));
    return picked && offers.some((o) => o.kind === picked) ? { offers, picked } : null;
  }
  const file = { filename: pick.filename, quant: pick.quant ?? undefined };
  const own = offers.find((o) => o.kind === "gguf" && o.repoId.toLowerCase() === pick.repoId.toLowerCase());
  if (own) return { offers: offers.map((o) => (o === own ? { ...o, ...file } : o)), picked: "gguf" };
  const only: DownloadOffer = {
    kind: "gguf",
    repoId: pick.repoId,
    loadKind: "gguf",
    ...file,
    title: TITLES.gguf,
    note: "",
    best: false,
    needsCard: false,
  };
  return { offers: [only], picked: "gguf" };
}
