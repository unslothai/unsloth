// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type PresentableGgufVariant = {
  filename: string;
  quant: string;
  display_label?: string | null;
  size_bytes: number;
  task_default?: boolean;
};

export type GgufVariantPresentationGroup<T extends PresentableGgufVariant> = {
  key: string;
  title: string | null;
  description: string | null;
  variants: T[];
};

// `.gguf` optional: an H3 quant key is the file stem; lazy quant group so the suffix wins. Same names as the backend's
// h3_partition: minimax_h3_fl2va_pruned-Q4_K, MiniMax-H3-FL2VA-Pruned-Q4_K_M, NAME-MiniMax-H3-Ref2VA-Q8_0.
const H3_FILENAME =
  /(?:^|[-_. ])(?:minimax[-_. ]?)?h3[-_. ]+(fl2va|ref2va)(?![a-z0-9])(?:[-_. ]pruned(?![a-z0-9]))?[-_. ]+(.+?)(?:\.gguf)?$/i;
const H3_TASKS = [/(?:^|[-_. ])fl2va?(?![a-z0-9])/i, /(?:^|[-_. ])ref2va?(?![a-z0-9])/i];
const PRUNED = /(?:^|[-_. ])pruned(?![a-z0-9])/i;
const GGUF_SHARD_SUFFIX = /-\d{5}-of-\d{5}$/i;
const PATH_SEPARATOR = /[\\/]/;

// Matches the backend's _apply_gguf_display_labels wording.
const H3_WORKFLOW_LABEL = {
  "text-frames": "Text & frames",
  "reference-media": "References",
} as const;

type H3Presentation = {
  group: "text-frames" | "reference-media";
  quantLabel: string;
  build: "Full" | "Pruned";
};

function h3PresentationFor(name: string): H3Presentation | null {
  const leaf = name.split(PATH_SEPARATOR).at(-1) ?? name;
  const match = H3_FILENAME.exec(leaf);
  // A file that names both modes is a merge and belongs to neither group.
  if (!match || H3_TASKS.every((task) => task.test(leaf))) {
    return null;
  }
  return {
    group:
      match[1].toLowerCase() === "ref2va" ? "reference-media" : "text-frames",
    quantLabel: match[2].replace(GGUF_SHARD_SUFFIX, ""),
    build: PRUNED.test(leaf) ? "Pruned" : "Full",
  };
}

function h3Presentation(
  variant: PresentableGgufVariant,
): H3Presentation | null {
  return h3PresentationFor(variant.filename);
}

export type H3Task = "fl2va" | "ref2va";

/** The one task a MiniMax-H3 video file can do; undefined for any other file. */
export function h3TaskOfFile(filename: string | null | undefined): H3Task | undefined {
  const h3 = h3PresentationFor(filename ?? "");
  return h3 ? (h3.group === "reference-media" ? "ref2va" : "fl2va") : undefined;
}

export function isUnusableH3Quant(filename: string): boolean {
  return h3PresentationFor(filename)?.quantLabel.toLowerCase() === "q2_k";
}

const QUANT_TOKEN_RE = /^(?:ud-)?(?:bf16|f16|f32|q\d\w*|iq\d\w*|tq\d\w*)$/i;

export function quantDisplayCase(q: string): string {
  const cut = q.lastIndexOf("/") + 1;
  const leaf = q.slice(cut);
  return QUANT_TOKEN_RE.test(leaf) ? q.slice(0, cut) + leaf.toUpperCase() : q;
}

// The backend keys a file naming no quant by its whole stem.
const HAS_QUANT_TOKEN_RE =
  /(?<![a-z0-9])(?:bf16|f16|f32|p?t?q\d\w*|iq\d\w*|mxfp\d\w*|nvfp\d\w*)(?![a-z0-9])/i;

/** The chip column caps at 7.2em, so never show a whole file stem. */
export function ggufQuantChipLabel(quant: string): string {
  const h3 = h3PresentationFor(quant);
  if (h3) return h3.quantLabel;
  return HAS_QUANT_TOKEN_RE.test(quant) ? quantDisplayCase(quant) : "GGUF";
}

export function ggufQuantDetailLabel(quant: string): string {
  const h3 = h3PresentationFor(quant);
  if (!h3) {
    return quant;
  }
  return `${H3_WORKFLOW_LABEL[h3.group]} · ${h3.quantLabel} · ${h3.build}`;
}

export function ggufVariantPickerLabel(
  variant: PresentableGgufVariant,
  options?: { h3Grouped?: boolean; hideH3PrunedBuild?: boolean },
): string {
  const h3 = options?.h3Grouped ? h3Presentation(variant) : null;
  if (h3) {
    return options?.hideH3PrunedBuild && h3.build === "Pruned"
      ? h3.quantLabel
      : `${h3.quantLabel} · ${h3.build}`;
  }
  return variant.display_label?.trim() || quantDisplayCase(variant.quant);
}

export function h3PickerHasOnlyPrunedBuilds(
  variants: readonly PresentableGgufVariant[],
): boolean {
  return (
    variants.length > 0 &&
    variants.every((variant) => h3Presentation(variant)?.build === "Pruned")
  );
}

export function groupGgufVariantsForPicker<T extends PresentableGgufVariant>(
  variants: readonly T[],
): GgufVariantPresentationGroup<T>[] {
  const classified = variants.map((variant) => ({
    variant,
    presentation: h3Presentation(variant),
  }));
  if (
    classified.length === 0 ||
    classified.some(({ presentation }) => presentation === null)
  ) {
    return [
      {
        key: "quantizations",
        title: null,
        description: null,
        variants: [...variants],
      },
    ];
  }

  const textFrames = classified
    .filter(({ presentation }) => presentation?.group === "text-frames")
    .map(({ variant }) => variant);
  const referenceMedia = classified
    .filter(({ presentation }) => presentation?.group === "reference-media")
    .map(({ variant }) => variant);

  return [
    {
      key: "text-frames",
      title: "Text / first and last frames",
      description: `Generate from a prompt, optionally using first and last frame images.${
        textFrames.some((variant) => isUnusableH3Quant(variant.filename))
          ? " Q2_K gives a broken picture; choose UD-Q2_K_XL or larger."
          : ""
      }`,
      variants: textFrames,
    },
    {
      key: "reference-media",
      title: "Reference media",
      description: `Add a reference picture or video. Sound is optional.${
        referenceMedia.some((variant) => isUnusableH3Quant(variant.filename))
          ? " Q2_K gives a broken picture and noise for sound; choose Q3_K or larger."
          : ""
      }`,
      variants: referenceMedia,
    },
  ].filter((group) => group.variants.length > 0);
}

export function preferredGgufVariantByGroup<T extends PresentableGgufVariant>(
  groups: readonly GgufVariantPresentationGroup<T>[],
  defaultVariant: string | null,
): Map<string, T | null> {
  // The server picks MiniMax-H3's file per task, so a load that names none takes the same one.
  return new Map(
    groups.map((group) => [
      group.key,
      group.variants.find((variant) => variant.task_default) ??
        group.variants.find((variant) => variant.quant === defaultVariant) ??
        null,
    ]),
  );
}

export function ggufVariantContextLength(
  variant: { context_length?: number | null },
  fallback: number | null,
): number | null {
  return variant.context_length === undefined ? fallback : variant.context_length;
}
