// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type MediaOffers, type ModelOffers, type OfferKind, offersInGroup, offersOf } from "../../lib/media-offers.ts";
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
  ggufFirst,
  listedGroupFor,
} from "../model-picker/components/model-selector/model-catalog.ts";
import type { SlowMediaRows } from "../../lib/slow-media-rows.ts";

export interface DownloadOffer {
  kind: OfferKind;
  repoId: string;
  loadKind: ModelArtifact["loadKind"];
  /** A single-file checkpoint, or the GGUF that was picked; a GGUF without one takes the file that leads its list. */
  filename?: string;
  quant?: string;
  variant?: string;
  title: string;
  note: string;
  best: boolean;
  needsCard: boolean;
  precision?: "none";
  weighEngines?: boolean;
}

export interface DownloadOffersHost {
  hostClass: HostClass;
  mediaOffers?: MediaOffers | null;
  slowRows?: SlowMediaRows | null;
}

const SMALLER = "Smaller files.";
const SMALLER_BUT_SLOW = "Smaller files, usually slower on this card.";

export function bestOffer(
  offers: readonly DownloadOffer[],
  refused: (offer: DownloadOffer) => boolean,
): DownloadOffer | undefined {
  const next = offers[0]?.best ? offers.find((o) => !refused(o)) : undefined;
  return next?.best || next?.kind === "gguf" ? next : undefined;
}

/** The files of a plan that tell which model it fetches: the text encoder has a precision of its own. */
export function modelFiles(entries: readonly { repo_id: string; files: readonly string[] }[]): string {
  const own = entries.map(({ repo_id, files }) => [repo_id, files.filter((file) => !file.includes("text_encoder")).sort()] as const);
  return JSON.stringify(own.filter(([, files]) => files.length > 0));
}

export function offerRows(
  offers: readonly DownloadOffer[],
  filesOf: (offer: DownloadOffer) => string | null,
  picked: OfferKind | null,
): DownloadOffer[] {
  const files = (kind: OfferKind) => {
    const offer = offers.find((o) => o.kind === kind);
    return offer ? filesOf(offer) : null;
  };
  const fast = files("fast_fp8");
  if (!fast || fast !== files("full")) return [...offers];
  const dropped = picked === "full" ? "fast_fp8" : "full";
  return offers.flatMap((o) =>
    o.kind === dropped ? [] : o.kind === "fast_fp8" ? { ...o, title: TITLES.full, note: FULL_NOTE } : o,
  );
}

/** Its sentence once the sizes are known: a large GGUF is no smaller download. */
export function noteForSize(note: string, smaller: boolean): string {
  return smaller ? note : note.replace(/^Smaller files/, "Larger files");
}

const FULL_NOTE = "The original weights. Needs the most memory.";

const TITLES: Record<OfferKind, string> = {
  fast_fp8: FAST_FP8,
  gguf: "GGUF",
  full: "Full model, 16-bit",
};

export function offerTitle({ title, quant }: Pick<DownloadOffer, "title" | "quant">): string {
  return quant ? `${title} (${quant})` : title;
}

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
  alone: boolean,
  { hostClass, slowRows }: DownloadOffersHost,
  { needsCard, fullIn8Bits, offers }: ModelOffers,
  first: boolean,
): string {
  if (needsCard) return "Needs a graphics card. On this PC one clip takes several hours.";
  if (kind === "fast_fp8") return `The full model in 8 bits.${first ? " The quickest on this card." : ""}`;
  if (kind === "gguf") {
    return !first && slowRowSuffix(artifact, hostClass, !alone, slowRows)
      ? SMALLER_BUT_SLOW
      : SMALLER;
  }
  if (hostClass === "cpu-only") {
    return `${offers.includes("gguf") ? "" : "Studio has no GGUF for this model. "}It runs on the processor, which is slow.`;
  }
  if (fullIn8Bits) return "The original weights. Studio turns them into Fast FP8 when it loads them.";
  return FULL_NOTE;
}

/** With our GGUF repository of the same name, where the server offers one that no list shows. */
function artifactsOf(group: CatalogGroup, catalog: CatalogGroup[], { mediaOffers }: DownloadOffersHost): ModelArtifact[] {
  const apart = catalog.filter(
    (g) =>
      g !== group &&
      Boolean(g.torchFreeOnly) !== Boolean(group.torchFreeOnly) &&
      g.scope === group.scope &&
      g.displayName === group.displayName,
  );
  const listed = [group, ...apart].flatMap((g) => g.artifacts);
  const repoId = `unsloth/${group.canonicalId.trim().split("/").pop()}-GGUF`;
  if (listed.some((a) => a.format === "gguf") || !offersOf(mediaOffers, repoId)) return listed;
  return [...listed, { repoId, format: "gguf", loadKind: "gguf", label: "GGUF" }];
}

const OTHER_FILES = /-(?:gguf|fp8|int8|nvfp4|nf4|nf4-diffusers|bnb-4bit)$/i;

/** The group of a Hub page. A model that the server offers but no list names has its 16-bit weights on the page itself. */
function groupOfPage(id: string, catalog: CatalogGroup[], { mediaOffers }: DownloadOffersHost): CatalogGroup | null {
  const wanted = id.trim().toLowerCase();
  const named = listedGroupFor(id, catalog);
  if (named?.artifacts.some((a) => a.format === "bf16")) return named;
  const mirrored = catalog.find((g) => g.artifacts.some((a) => a.fetchedFrom?.toLowerCase() === wanted));
  if (mirrored) return mirrored;
  if (OTHER_FILES.test(wanted) || !offersOf(mediaOffers, wanted) || !catalog.length) return named;
  return {
    canonicalId: id,
    displayName: id,
    description: "",
    scope: catalog[0].scope,
    artifacts: [{ repoId: id, format: "bf16", loadKind: "pipeline", label: "BF16", denseQuantable: true }],
  };
}

/** The builds of the model `id` belongs to, best for this PC first; empty when Studio does not know them. */
export function downloadOffersFor(
  id: string,
  catalog: CatalogGroup[],
  host: DownloadOffersHost,
  group = listedGroupFor(id, catalog),
): DownloadOffer[] {
  if (!group || (group.scope !== "image" && group.scope !== "video")) return [];
  const model =
    offersInGroup(host.mediaOffers, group, id) ?? offersOf(host.mediaOffers, ...group.artifacts.map((a) => a.repoId));
  if (!model) return [];
  const artifacts = artifactsOf(group, catalog, host);
  const wanted = id.trim().toLowerCase();
  const listed = [...artifacts].sort(
    (a, b) => Number(b.repoId.toLowerCase() === wanted) - Number(a.repoId.toLowerCase() === wanted),
  );
  const pipeline = listed.find((a) => a.format === "bf16" && a.loadKind === "pipeline");
  const artifactFor = (kind: OfferKind) => {
    if (kind === "gguf") return listed.find((a) => a.format === "gguf");
    if (kind === "fast_fp8") return pipeline;
    const own = listed[0].repoId.toLowerCase() === wanted && listed[0].format === "bf16" ? listed[0] : null;
    return own ?? pipeline ?? listed.find((a) => a.format === "bf16");
  };
  const in8Bits = model.fullIn8Bits && artifactFor("full")?.loadKind === "pipeline";
  const order = model.fullIn8Bits && !in8Bits ? ggufFirst(model.offers, (kind) => kind === "gguf") : model.offers;
  const built = order.flatMap((kind) => {
    const artifact = artifactFor(kind);
    return artifact ? { kind, artifact } : [];
  });
  return built.map(({ kind, artifact }, i) => ({
    kind,
    repoId: artifact.repoId,
    loadKind: artifact.loadKind,
    filename: artifact.filename,
    title: TITLES[kind],
    note: noteOf(kind, artifact, artifacts.length === 1, host, { ...model, fullIn8Bits: in8Bits }, i === 0),
    best: i === 0 && (kind !== "full" || in8Bits) && !model.needsCard,
    needsCard: model.needsCard,
    precision: kind === "full" && built.some((o) => o.kind === "fast_fp8") ? "none" : undefined,
    weighEngines: kind === "gguf" && model.weighEngines,
  }));
}

export interface OfferPick {
  repoId: string;
  kind?: string;
  filename?: string;
  quant?: string | null;
  /** The precision set under Advanced: "none" is the 16-bit model. */
  precision?: string | null;
}

const in16Bits = (offer: DownloadOffer): DownloadOffer =>
  offer.kind === "full" ? { ...offer, precision: "none", best: false, note: FULL_NOTE } : offer;

/** The offers of a download that was asked for and which of them it is, the best one when none was named; a GGUF Studio does not list is its own only offer. */
export function offersOfPick(
  pick: OfferPick,
  catalog: CatalogGroup[],
  host: DownloadOffersHost,
): { offers: DownloadOffer[]; picked: OfferKind } | null {
  if (pick.kind === undefined) {
    const offers = downloadOffersFor(pick.repoId, catalog, host, groupOfPage(pick.repoId, catalog, host));
    return offers.length ? { offers, picked: offers[0].kind } : null;
  }
  const offers = downloadOffersFor(pick.repoId, catalog, host);
  if (pick.kind !== "gguf") {
    const { precision } = pick;
    // Another precision is no offer of the list, nor is a bnb-4bit or FP8 checkpoint.
    if (precision && precision !== "auto" && precision !== "none") return null;
    const listed = artifactForRepoId(pick.repoId, catalog)?.artifact;
    const picked = listed && offerKindOf(listed, precision === "none" ? [] : offers.map((o) => o.kind));
    if (!picked || !offers.some((o) => o.kind === picked)) return null;
    return { offers: precision === "none" ? offers.map(in16Bits) : offers, picked };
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
