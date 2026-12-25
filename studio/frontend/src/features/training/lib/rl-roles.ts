// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's unrelated React exports.
import { isTextDiffusionModelId } from "@/features/hub/lib/model-capabilities";
import type { TrainingMethod, TrainingObjective } from "@/types/training";
import { methodSetsObjective } from "./training-methods";

export type RlObjective = Exclude<TrainingObjective, "sft">;

/** RL needs a text dataset and a text or vision-language model; the backend refuses the rest. */
export function rlObjectiveSupported(s: {
  modelType: string | null;
  selectedModel?: string | null;
  isEmbeddingModel?: boolean;
  isDatasetImage?: boolean | null;
  isDatasetAudio?: boolean;
}): boolean {
  return (
    !s.isEmbeddingModel &&
    !s.isDatasetImage &&
    !s.isDatasetAudio &&
    s.modelType !== "decision" &&
    s.modelType !== "embeddings" &&
    s.modelType !== "audio" &&
    !isTextDiffusionModelId(s.selectedModel)
  );
}

export function effectiveTrainingObjective(s: {
  modelType: string | null;
  selectedModel?: string | null;
  isEmbeddingModel?: boolean;
  isDatasetImage?: boolean | null;
  isDatasetAudio?: boolean;
  isVisionModel?: boolean;
  trainingMethod?: TrainingMethod;
  trainingObjective: TrainingObjective;
}): TrainingObjective {
  if (!rlObjectiveSupported(s) || methodSetsObjective(s.trainingMethod)) {
    return "sft";
  }
  // The backend refuses DPO/ORPO for vision-language models (no token_type_ids in TRL's batches).
  return s.isVisionModel && isPreferenceObjective(s.trainingObjective)
    ? "sft"
    : s.trainingObjective;
}

/** RL keeps the stored streaming choice for when SFT comes back (the payload drops it); other
 * streaming blockers clear it. */
export function streamingBlockersClearChoice(
  blockers: readonly string[],
): boolean {
  return blockers.some((blocker) => blocker !== "rlObjective");
}

export function isPreferenceObjective(objective: TrainingObjective): boolean {
  return objective === "dpo" || objective === "orpo";
}
export type RlRole = "prompt" | "answer" | "chosen" | "rejected" | "system";

// Mirrors RL_ROLES / _REQUIRED_ROLES / _AUTO_ROLE_NAMES in studio/backend/core/training/rl.py.
export const RL_ROLES: Record<RlObjective, readonly RlRole[]> = {
  dpo: ["prompt", "chosen", "rejected", "system"],
  orpo: ["prompt", "chosen", "rejected", "system"],
  grpo: ["prompt", "answer", "system"],
};
// A preference set's prompt can be the opening turns its chosen and rejected conversations share.
export const RL_REQUIRED_ROLES: Record<RlObjective, readonly RlRole[]> = {
  dpo: ["chosen", "rejected"],
  orpo: ["chosen", "rejected"],
  grpo: ["prompt"],
};
export const RL_ROLE_ALIASES: Record<RlRole, readonly string[]> = {
  prompt: ["prompt", "question", "instruction", "problem", "query", "input"],
  answer: [
    "answer",
    "solution",
    "final_answer",
    "target",
    "label",
    "output",
    "response",
    "completion",
    "expected_answer",
    "answerkey",
    "answers",
  ],
  chosen: [
    "chosen",
    "accepted",
    "preferred",
    "chosen_response",
    "response_chosen",
  ],
  rejected: [
    "rejected",
    "dispreferred",
    "rejected_response",
    "response_rejected",
  ],
  system: ["system", "system_prompt"],
};

/** A column the user set to Ignore: never auto-mapped to a role (backend _IGNORE_ROLE). */
export const RL_IGNORE = "ignore";

export function resolveRlMapping(
  objective: RlObjective,
  columns: readonly string[],
  mapping: Record<string, string>,
): Record<string, string> {
  const roles = RL_ROLES[objective];
  const out: Record<string, string> = {};
  for (const [column, role] of Object.entries(mapping)) {
    if (
      columns.includes(column) &&
      (roles as readonly string[]).includes(role) &&
      !Object.values(out).includes(role)
    ) {
      out[column] = role;
    }
  }
  for (const role of roles) {
    if (Object.values(out).includes(role)) {
      continue;
    }
    // Aliases in backend priority order: Alpaca `instruction` beats an earlier `input`.
    const column = RL_ROLE_ALIASES[role]
      .map((alias) =>
        columns.find(
          (c) =>
            c.toLowerCase() === alias &&
            !(c in out) &&
            mapping[c] !== RL_IGNORE,
        ),
      )
      .find((c) => c !== undefined);
    if (column) {
      out[column] = role;
    }
  }
  return out;
}

/** Columns training adds to a text prompt: the passage it asks about, its answer options, or an
 * Alpaca input. Mirrors _prompt_sources in studio/backend/core/training/rl.py. */
export function joinedPromptColumns(
  objective: RlObjective,
  columns: readonly string[],
  mapping: Record<string, string>,
  compareTo: readonly string[],
  row: Record<string, unknown> | null,
): { before: string[]; after: string[] } {
  const none = { before: [], after: [] };
  const roles = resolveRlMapping(objective, columns, mapping);
  const columnOf = (role: RlRole) =>
    Object.keys(roles).find((column) => roles[column] === role);
  const prompt = columnOf("prompt");
  const answer = columnOf("answer");
  if (!prompt || typeof row?.[prompt] !== "string") return none;
  const free = (column: string) =>
    columns.includes(column) &&
    !(column in roles) &&
    mapping[column] !== RL_IGNORE;
  const unread = (column: string) => free(column) && !compareTo.includes(column);
  if (prompt.toLowerCase() === "instruction") {
    const input = columns.find(
      (column) => column.toLowerCase() === "input" && unread(column),
    );
    return input !== undefined && typeof row[input] === "string"
      ? { before: [], after: [input] }
      : none;
  }
  if (objective !== "grpo" || !answer) return none;
  const passages = unread("context")
    ? ["context"]
    : ["passage", "article"].filter(unread);
  const before =
    prompt === "question" &&
    answer !== "context" &&
    passages.length === 1 &&
    typeof (row[passages[0]] ?? "") === "string"
      ? passages
      : [];
  const options = ["choices", "options"].find(
    (column) => unread(column) && typeof row[column] === "object",
  );
  return { before, after: options ? [options] : [] };
}

export function missingRlRoles(
  objective: RlObjective,
  columns: readonly string[],
  mapping: Record<string, string>,
): RlRole[] {
  const mapped = new Set(
    Object.values(resolveRlMapping(objective, columns, mapping)),
  );
  return RL_REQUIRED_ROLES[objective].filter((role) => !mapped.has(role));
}

/** GRPO reward compare_to columns the dataset cannot supply ("answer" is the renamed answer role). */
export function missingRewardColumns(
  compareTo: readonly string[],
  columns: readonly string[],
  mapping: Record<string, string>,
): string[] {
  const hasAnswer = Object.values(
    resolveRlMapping("grpo", columns, mapping),
  ).includes("answer");
  return [...new Set(compareTo)].filter((column) =>
    column === "answer" ? !hasAnswer : !columns.includes(column),
  );
}

/** Try it's row: an edited reference replaces every raw compare_to cell (the answer role's
 * cell is replaced by the backend), so each selected reward scores against the edit. */
export function rowWithReference(
  row: Record<string, unknown>,
  reference: string | null,
  compareTo: readonly unknown[],
): Record<string, unknown> {
  if (reference === null) return row;
  // Saved rules trim compare_to, so an editor draft's " total " reads column "total".
  const cells = compareTo
    .map((c) => (typeof c === "string" ? c.trim() : c))
    .filter(
      (c): c is string => typeof c === "string" && c !== "answer" && Object.hasOwn(row, c),
    );
  return { ...row, ...Object.fromEntries(cells.map((c) => [c, reference])) };
}

/** Adds rewards to a run's selection up to ``max``. Existing entries are never dropped, even
 * past the limit (an imported YAML can carry more; Start reports that). */
export function withAddedRewards<T extends { name: string; weight: number }>(
  current: readonly T[],
  names: readonly string[],
  max: number,
): (T | { name: string; weight: number })[] {
  const taken = new Set(current.map((r) => r.name));
  const room = Math.max(0, max - current.length);
  const added = [...new Set(names)]
    .filter((name) => !taken.has(name))
    .slice(0, room)
    .map((name) => ({ name, weight: 1 }));
  return [...current, ...added];
}

/** The selection after saving ``saved`` from the editor opened on ``original`` (a bundled
 * reward's copy, or a rename): it takes the original's place and weight when that was selected. */
export function withSavedReward<T extends { name: string; weight: number }>(
  current: readonly T[],
  original: string | undefined,
  saved: string,
  max: number,
): (T | { name: string; weight: number })[] {
  if (!original || original === saved || !current.some((r) => r.name === original)) {
    return withAddedRewards(current, [saved], max);
  }
  return current
    .filter((r) => r.name !== saved)
    .map((r) => (r.name === original ? { ...r, name: saved } : r));
}

/** The selection after deleting user reward ``name``: it stays when a bundled reward of that
 * name exists, since the run then uses the bundled one. */
export function withoutDeletedReward<T extends { name: string }>(
  selected: readonly T[],
  name: string,
  library: readonly { name: string; source: string }[],
): T[] {
  if (library.some((r) => r.name === name && r.source === "bundled")) {
    return [...selected];
  }
  return selected.filter((r) => r.name !== name);
}

/** The row column Try it shows as the reference: the first selected reward's compare_to
 * column ("answer" is the mapped answer role), else the answer role. */
export function tryItReferenceColumn(
  compareTo: readonly unknown[],
  answerColumn: string | undefined,
  row: Record<string, unknown> | null,
): string | undefined {
  const first = compareTo.find((c): c is string => typeof c === "string");
  if (first && first !== "answer" && row && Object.hasOwn(row, first)) {
    return first;
  }
  return answerColumn;
}

export function isRlRole(name: string): name is RlRole {
  return Object.hasOwn(RL_ROLE_ALIASES, name);
}

/** Roles, then GRPO reward compare_to columns, the dataset can't supply; Start stays off for any. */
export function rlStartMissing(
  objective: RlObjective,
  columns: readonly string[],
  mapping: Record<string, string>,
  compareTo: readonly string[],
): string[] {
  const missing: string[] = missingRlRoles(objective, columns, mapping);
  if (objective === "grpo" && missing.length === 0) {
    missing.push(...missingRewardColumns(compareTo, columns, mapping));
  }
  return missing;
}

/** resolveRlMapping, keeping other objectives' roles so switching back restores them. */
export function syncRlMapping(
  objective: RlObjective,
  columns: readonly string[],
  mapping: Record<string, string>,
): Record<string, string> {
  const active: readonly string[] = RL_ROLES[objective];
  const next = resolveRlMapping(objective, columns, mapping);
  for (const [column, role] of Object.entries(mapping)) {
    if (
      !active.includes(role) &&
      columns.includes(column) &&
      !(column in next)
    ) {
      next[column] = role;
    }
  }
  return next;
}
