// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { modelPathIdentity } from "../../lib/model-path-identity.ts";
import { explicitFamily } from "../model-picker/components/model-selector/family-override.ts";
import { currentMediaCatalog } from "./catalog-store.ts";
import {
  type FastName,
  type MediaScope,
  type RecipeRow,
  lookupRecommendedSettings,
} from "./media-catalog.ts";
import { savedSettingsFor } from "./saved-settings-store.ts";

export type Recipe = {
  steps: number;
  guidance: number;
  width?: number;
  height?: number;
  source: "saved" | "recommended" | "family" | "guess";
};

type StepsAndGuidance = { steps: number; guidance: number };
/** What the loaded model answers with. */
type ReportedSettings = StepsAndGuidance & { fromLora?: boolean };
type Size = { width: number; height: number };

export const IMAGE_DEFAULT_GEN: StepsAndGuidance = { steps: 9, guidance: 0 };
export const VIDEO_DEFAULT_GEN: StepsAndGuidance = { steps: 8, guidance: 1 };
export const SIZES_BEFORE_ANSWER: ReadonlyArray<Size & { match: string }> = [
  { match: "minimax-h3-image", width: 2048, height: 2048 },
  { match: "sdxl-turbo", width: 512, height: 512 },
  { match: "sd_xl_turbo", width: 512, height: 512 },
];

const fold = (text: string) => text.toLowerCase().replace(/[-_.\s]+/g, "-");

// Reads a name as core/inference/fast_model_names.py does; model_recipe_names.json pins both.
const WEIGHT_FILE = /\.(?:gguf|safetensors|sft|ckpt|pt|pth|bin)$/i;
const CAMEL_CASE = /(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])/g;
const STEP_COUNT =
  /(?<![a-z0-9.])([1-9]|1[0-6])(?:steps?(?![a-z0-9])|[-_ ]steps?(?![a-z0-9]|[-_ ]\d))/;
const JOINED_COUNT =
  /(schnell|dmd|lightning|lcm|turbo|hyper|flash|distilled)(?=(?:[1-9]|1[0-6])(?:steps?(?![a-z0-9])|[-_ ]steps?(?![a-z0-9]|[-_ ]\d)))/g;
const NEGATED = /(?<![a-z0-9])(?:de|un|non|no|not|pre|cfg|guidance)[^a-z0-9]+$/;
const PLAIN_WORDS = new Set(["hyper", "flash"]);
const NAME_ENDS =
  "(?=[^a-z0-9]*$|[^a-z0-9]+(?:sd|flux|gguf|diffusers|lora|merged?|unet|v?\\d|i?q\\d|fp?\\d|bf\\d|int\\d))";

const namePatterns = new Map<string, RegExp>();
function namePattern(name: string): RegExp {
  let pattern = namePatterns.get(name);
  if (!pattern) {
    const word = name === "dmd" ? "dmd2?" : name;
    const ends = PLAIN_WORDS.has(name) ? NAME_ENDS : "";
    pattern = new RegExp(`(?<![a-z0-9])${word}(?![a-z0-9])${ends}`, "g");
    namePatterns.set(name, pattern);
  }
  return pattern;
}

function nameSegments(id: string): string[] {
  const identity = modelPathIdentity(id);
  const parts = identity.split(/[/\\]+/).filter(Boolean);
  const local = identity !== id && !/models--/i.test(id);
  return (local || parts.length < 2 ? parts : parts.slice(1)).reverse();
}

function segmentSteps(
  segment: string,
  fastNames: readonly FastName[],
): number | null {
  const name = segment
    .replace(WEIGHT_FILE, "")
    .replace(CAMEL_CASE, "-")
    .toLowerCase()
    .replace(JOINED_COUNT, "$1-");
  const count = STEP_COUNT.exec(name);
  if (count) return Number(count[1]);
  const said = fastNames.find((fast) =>
    [...name.matchAll(namePattern(fast.name))].some(
      (hit) => !NEGATED.test(name.slice(0, hit.index)),
    ),
  );
  return said?.steps ?? null;
}

function fastSteps(
  kind: MediaScope,
  ids: readonly string[],
  namesModel: (segment: string) => boolean,
): number | null {
  const fastNames = currentMediaCatalog().recipes?.[kind].fastNames ?? [];
  for (const segment of ids.flatMap(nameSegments)) {
    const steps = segmentSteps(segment, fastNames);
    if (steps !== null) return steps;
    if (namesModel(segment)) return null;
  }
  return null;
}

interface Match {
  recipe: StepsAndGuidance;
  hinted: boolean;
}

function withFastName(
  row: RecipeRow | undefined,
  fallback: StepsAndGuidance,
  steps: () => number | null,
): Match {
  const fast = row && row.fastGuidance === undefined ? null : steps();
  if (fast !== null) {
    return {
      recipe: { steps: fast, guidance: row?.fastGuidance ?? fallback.guidance },
      hinted: true,
    };
  }
  return {
    recipe: row ? { steps: row.steps, guidance: row.guidance } : fallback,
    hinted: false,
  };
}

const imageRows = () => currentMediaCatalog().recipes?.image.rows ?? [];

const namesBase = (file: string) =>
  WEIGHT_FILE.test(file) &&
  (file.toLowerCase().split(/[/\\]/).pop() ?? "").split(/[^a-z0-9]+/).includes("base");

function imageRow(id: string): RecipeRow | undefined {
  const name = modelPathIdentity(id).toLowerCase();
  const folded = fold(name);
  const row = imageRows().find((entry) =>
    entry.exact
      ? name === entry.match
      : name.includes(entry.match) || folded.includes(fold(entry.match)),
  );
  // As on the backend: "flux-2-klein-4b-mix-base.safetensors" is made from the undistilled model.
  return row?.match === "flux.2-klein" && namesBase(name)
    ? (imageRows().find((entry) => entry.match === "flux.2-klein-base") ?? row)
    : row;
}

const namesImageModel = (segment: string) =>
  imageRow(segment) !== undefined ||
  imageRows().some(
    (row) => row.exact && `-${fold(segment)}-`.includes(`-${fold(row.match)}-`),
  );

const imageFastSteps = (id: string) =>
  fastSteps("image", [id], namesImageModel);

const hintsOnly = new WeakSet<StepsAndGuidance>();

function matchImage(id: string): Match {
  const row = imageRow(id);
  const match = withFastName(row, IMAGE_DEFAULT_GEN, () => imageFastSteps(id));
  if (!row && match.hinted) hintsOnly.add(match.recipe);
  return match;
}

export function imageDefaultsFor(repoId: string): StepsAndGuidance {
  return matchImage(repoId).recipe;
}

export function isGuessedImageRecipe(
  recipe: StepsAndGuidance | null | undefined,
): boolean {
  return (
    recipe === IMAGE_DEFAULT_GEN || (recipe ? hintsOnly.has(recipe) : false)
  );
}

export function defaultSizeFor(repoId: string): Size | null {
  const id = modelPathIdentity(repoId).toLowerCase();
  const sizes =
    currentMediaCatalog().recipes?.image.sizes ?? SIZES_BEFORE_ANSWER;
  const hit = sizes.find(
    (entry) => id.includes(entry.match) || fold(id).includes(fold(entry.match)),
  );
  return hit ? { width: hit.width, height: hit.height } : null;
}

const FAMILY_NAMES_THE_VARIANT = new Set(["flux.3-klein", "flux.3-klein-base"]);

const DISTILLED_CHECKPOINT_FAMILY: Readonly<Record<string, string>> = {
  "hunyuanimage-2.1-distilled": "hunyuanimage",
  "hunyuanimage2.1-distilled": "hunyuanimage",
  "anima-turbo": "anima",
  "chroma1-hd-flash": "chroma",
  "chroma1-flash": "chroma",
  "chroma-flash": "chroma",
};

function fileNamesOtherCheckpoint(
  repoId: string,
  ggufFilename: string,
): boolean {
  const family = DISTILLED_CHECKPOINT_FAMILY[imageRow(repoId)?.match ?? ""];
  const file = ggufFilename.split(/[\\/]/).pop()?.toLowerCase() ?? "";
  return family !== undefined && file.includes(family);
}

const withFile = (repoId: string, file: string) => {
  const folder = repoId.replace(/[\\/]+$/, "");
  const holdsFile = folder
    .replace(/\\/g, "/")
    .endsWith(`/${file.replace(/\\/g, "/")}`);
  return holdsFile ? folder : `${folder}/${file}`;
};

/** A GGUF filename that names a model outranks its repo, as on the backend: realrebelai/KREA-2_GGUFs holds Base and Turbo. */
export function imageDefaultsKeyFor(
  repoId: string,
  familyOverride: unknown,
  ggufFilename?: string | null,
): string {
  const family = explicitFamily(familyOverride);
  if (family && FAMILY_NAMES_THE_VARIANT.has(family)) return family;
  if (ggufFilename && imageRow(ggufFilename)) return ggufFilename;
  if (ggufFilename && fileNamesOtherCheckpoint(repoId, ggufFilename))
    return family ?? ggufFilename;
  const fileDecides =
    ggufFilename &&
    (imageFastSteps(ggufFilename) !== null ||
      nameSegments(ggufFilename).some(namesImageModel));
  const row = imageRow(repoId);
  if (row)
    return ggufFilename &&
      (fileDecides || (row.match === "flux.2-klein" && namesBase(ggufFilename)))
      ? withFile(repoId, ggufFilename)
      : repoId;
  const id = fileDecides ? ggufFilename : repoId;
  if (!family) return id;
  return imageFastSteps(id) === null
    ? family
    : [family, ...nameSegments(id).reverse()].join("/");
}

const videoRows = () => currentMediaCatalog().recipes?.video.rows ?? [];

function keyStartsWord(key: string, text: string): boolean {
  for (let at = text.indexOf(key); at >= 0; at = text.indexOf(key, at + 1)) {
    if (at === 0 || !/[a-z]/.test(text[at - 1])) return true;
  }
  return false;
}

function videoRow(id: string, family?: string): RecipeRow | undefined {
  const whole = modelPathIdentity(id)
    .toLowerCase()
    .replace(/[\\/]+$/, "");
  const name = whole.split(/[\\/]/).pop() ?? "";
  return videoRows().find((row) => {
    if (
      row.family &&
      row.family !== family &&
      !fold(whole).includes(row.family)
    )
      return false;
    const text = row.nameOnly ? name : whole;
    return (
      keyStartsWord(row.match, text) ||
      keyStartsWord(fold(row.match), fold(text))
    );
  });
}

const LTX_VERSION =
  /(?<![a-z0-9])ltx(?:v|[-_ ]?video)?[-_ ]?2(?:[._]([0-9]+)(?![0-9])|([0-9])(?![0-9a-z])|(?![0-9a-z]|[._][0-9]))/g;

function ltxMinor(text: string): number | undefined {
  for (const found of text.matchAll(LTX_VERSION)) {
    if (found[2] === undefined || Number(found[2]) >= 4)
      return Number(found[1] ?? found[2] ?? 0);
  }
  return undefined;
}

function ltxNamedMinor(ids: readonly string[]): number | undefined {
  return ids
    .flatMap((id) => modelPathIdentity(id).toLowerCase().split(/[\\/]/).reverse())
    .map(ltxMinor)
    .find((minor) => minor !== undefined);
}

/** As the backend: the first of file, then repo leaf naming a variant decides; distill beats dev. */
function ltx25Variant(
  path: string,
  family?: string,
): "distilled" | "dev" | null {
  const segments = path
    .toLowerCase()
    .replace(/[\\/]+$/, "")
    .split(/[\\/]/);
  const local = /^([\\/~.]|[a-z]:)/.test(path.toLowerCase());
  const fileLeaf = segments[segments.length - 1] ?? "";
  const repoLeaf = local
    ? segments[segments.length - 2]
    : segments.length >= 3
      ? segments[1]
      : undefined;
  const names = repoLeaf ? [fileLeaf, repoLeaf] : [fileLeaf];
  const minor = [...names, ...segments.slice(0, -1).reverse()]
    .map(ltxMinor)
    .find((m) => m !== undefined);
  if (family ? family !== "ltx-2.5" : minor !== 4 && minor !== 5) return null;
  for (const name of names) {
    if (/(?<![a-z0-9])distill/.test(name)) return "distilled";
    if (/(?<![a-z0-9])(?:dev|full|sft)(?![a-z0-9])|transformer_full/.test(name))
      return "dev";
  }
  return "distilled";
}

function matchVideo(
  repoId: string,
  filename?: string | null,
  family?: string,
): Match & { named: boolean } {
  const ltx25 = currentMediaCatalog().recipes?.video.ltx25;
  const variant =
    ltx25 &&
    ltx25Variant(filename ? withFile(repoId, filename) : repoId, family);
  if (ltx25 && variant) {
    const { steps, guidance } = ltx25[variant];
    return { recipe: { steps, guidance }, hinted: false, named: true };
  }
  const ids = filename ? [filename, repoId] : [repoId];
  const own = ids
    .map((id) => videoRow(id, family))
    .find((row) => row !== undefined);
  // As the backend: a known family decides over a name, except where the name says a fast build.
  const row =
    own && own.fastGuidance === undefined
      ? own
      : ((family ? videoRow(family) : undefined) ?? own);
  const ltx23 = currentMediaCatalog().recipes?.video.ltx23;
  const match = withFastName(
    row?.match === "ltx" && ltx23 && ltxNamedMinor(ids) === 3
      ? { ...row, ...ltx23 }
      : row,
    VIDEO_DEFAULT_GEN,
    () => fastSteps("video", ids, (segment) => videoRow(segment) !== undefined),
  );
  return { ...match, named: own !== undefined };
}

export function videoDefaultsFor(
  repoId: string,
  family?: string,
): StepsAndGuidance {
  return matchVideo(repoId, null, family?.toLowerCase()).recipe;
}

export function videoDefaultsKeyFor(
  repoId: string,
  familyOverride: string,
): string {
  const family = explicitFamily(familyOverride);
  if (family?.toLowerCase() === "ltx-2.5") return repoId;
  return videoDefaultsFor(repoId) === VIDEO_DEFAULT_GEN
    ? (family ?? repoId)
    : repoId;
}

function builtInRecipe(
  kind: MediaScope,
  repoId: string,
  filename?: string | null,
  family?: string,
): Recipe {
  if (kind === "video") {
    const { recipe, hinted, named } = matchVideo(
      repoId,
      filename,
      family?.toLowerCase(),
    );
    const guess = recipe === VIDEO_DEFAULT_GEN;
    return {
      ...recipe,
      source: guess ? "guess" : named && !hinted ? "recommended" : "family",
    };
  }
  const key = imageDefaultsKeyFor(repoId, family, filename);
  const { recipe, hinted } = matchImage(key);
  const guess = recipe === IMAGE_DEFAULT_GEN;
  return {
    ...recipe,
    ...defaultSizeFor(key),
    source: guess
      ? "guess"
      : hinted || key === family
        ? "family"
        : "recommended",
  };
}

export interface ModelRef {
  repoId: string;
  filename?: string | null;
  family?: string | null;
}

export function recommendedRecipe(
  kind: MediaScope,
  { repoId, filename, family }: ModelRef,
  reported?: ReportedSettings | null,
): Recipe {
  const forced = explicitFamily(family);
  const builtIn = builtInRecipe(kind, repoId, filename, forced);
  const published = forced
    ? null
    : lookupRecommendedSettings(repoId, kind, currentMediaCatalog(), filename);
  if (published) {
    // A speed LoRA needs its own steps, not those published for the model alone.
    const { steps, guidance } = reported?.fromLora ? reported : published;
    const { width, height } = published.width ? published : builtIn;
    const size = width && height ? { width, height } : {};
    return { steps, guidance, ...size, source: "recommended" };
  }
  if (
    !reported ||
    (reported.steps === builtIn.steps && reported.guidance === builtIn.guidance)
  )
    return builtIn;
  const source = builtIn.source === "guess" ? "family" : builtIn.source;
  const { steps, guidance } = reported;
  return { ...builtIn, steps, guidance, source };
}

export function recipeFor(
  kind: MediaScope,
  repoId: string,
  model: Omit<ModelRef, "repoId"> = {},
  reported?: ReportedSettings | null,
): Recipe {
  const recommended = recommendedRecipe(kind, { ...model, repoId }, reported);
  const saved = savedSettingsFor(kind, repoId, model.filename);
  return saved ? { ...recommended, ...saved, source: "saved" } : recommended;
}
