// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UNSLOTH_LLAMA_CPP_NAME } from "./llama-cpp-name.ts";

export type LlamaJobState = "idle" | "running" | "success" | "error";
export type LlamaJobOperation = "update" | "switch" | null;

interface LlamaJob {
  state: LlamaJobState;
  operation: LlamaJobOperation;
}

interface IdentifiedLlamaJob extends LlamaJob {
  startedAt: string | null;
}

export type OwnedLlamaSwitchOutcome =
  | "running"
  | "success"
  | "error"
  | "interrupted";

export function ownedLlamaSwitchOutcome(
  job: IdentifiedLlamaJob,
  acceptedStartedAt: string | null,
): OwnedLlamaSwitchOutcome {
  if (
    !acceptedStartedAt ||
    job.startedAt !== acceptedStartedAt ||
    job.operation !== "switch"
  ) {
    return "interrupted";
  }
  return job.state === "idle" ? "interrupted" : job.state;
}

/** Adopting a backend switch job would mark a pending update applied. */
export function llamaUpdateAdoptsRunningJob(
  reason: string | null | undefined,
  job: LlamaJob,
): boolean {
  return reason === "already_running" && job.operation !== "switch";
}

export interface LlamaUpdatePresentation {
  applying: boolean;
  visible: boolean;
  running: boolean;
}

export function llamaUpdatePresentation(
  updateAvailable: boolean,
  job: LlamaJob,
): LlamaUpdatePresentation {
  if (job.state !== "running") {
    return { applying: false, visible: updateAvailable, running: false };
  }
  const switching = job.operation === "switch";
  return {
    applying: !switching,
    visible: !switching,
    running: true,
  };
}

export type UpdateComponent = "llama.cpp" | "whisper.cpp" | "audio.cpp";

export interface UpdateComponentFlags {
  llama: boolean;
  whisper: boolean;
  audio: boolean;
}

// Key order matches the job installation order.
const UPDATE_COMPONENT_KEYS: Record<
  UpdateComponent,
  keyof UpdateComponentFlags
> = {
  "llama.cpp": "llama",
  "whisper.cpp": "whisper",
  "audio.cpp": "audio",
};

export function updateComponentKey(
  component: UpdateComponent,
): keyof UpdateComponentFlags {
  return UPDATE_COMPONENT_KEYS[component];
}

export function updateBannerComponents(
  pending: UpdateComponentFlags,
): UpdateComponent[] {
  return (Object.keys(UPDATE_COMPONENT_KEYS) as UpdateComponent[]).filter(
    (component) => pending[UPDATE_COMPONENT_KEYS[component]],
  );
}

export function audibleComponents(
  listed: readonly UpdateComponent[],
  muted: UpdateComponentFlags,
): UpdateComponent[] {
  return listed.filter((component) => !muted[UPDATE_COMPONENT_KEYS[component]]);
}

export function updateBannerAllowed(
  listed: readonly UpdateComponent[],
  due: UpdateComponentFlags,
  muted: UpdateComponentFlags,
  open: boolean,
): boolean {
  const audible = audibleComponents(listed, muted);
  return (
    audible.length > 0 &&
    (open || audible.some((component) => due[UPDATE_COMPONENT_KEYS[component]]))
  );
}

export function heldJobRows<T>(
  held: T[] | null,
  applying: boolean,
  live: T[],
): T[] | null {
  if (!applying) {
    return null;
  }
  return held ?? (live.length > 0 ? live : null);
}

export function updateComponentName(component: UpdateComponent): string {
  return component === "llama.cpp" ? UNSLOTH_LLAMA_CPP_NAME : component;
}

export function updateComponentsLabel(
  components: readonly UpdateComponent[],
): string {
  const names = components.map(updateComponentName);
  if (names.length <= 1) {
    return names[0] ?? UNSLOTH_LLAMA_CPP_NAME;
  }
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** Job `to_tag` is always llama.cpp's. */
export function updateToastTag(
  component: UpdateComponent,
  jobTag: string | null | undefined,
  offerTag: string | null | undefined,
): string | null {
  const preferred = component === "llama.cpp" ? jobTag : offerTag;
  return preferred ?? offerTag ?? jobTag ?? null;
}

export function heldUpdateBannerPref(
  held: boolean | null,
  inFlight: boolean,
  live: boolean,
): boolean | null {
  return inFlight ? (held ?? live) : null;
}

/** Installed tags are normalized but fork identities are not, so trust `updateAvailable`. */
export function llamaReleaseChanged(
  updateAvailable: boolean,
  installedTag: string | null,
  latestTag: string | null,
): boolean {
  return Boolean(
    updateAvailable && installedTag && latestTag && installedTag !== latestTag,
  );
}

export function llamaUpdateToastMessage({
  component,
  migrating,
  jobMessage,
  updatedTag,
  reloadRequired,
}: {
  component: string;
  migrating: boolean;
  jobMessage: string | null | undefined;
  updatedTag: string | null;
  reloadRequired: boolean | null | undefined;
}): string {
  const reloadHint = reloadRequired
    ? /(^|\s)Reloaded \S/.test(jobMessage ?? "")
      ? " Your model was reloaded."
      : " Reload your model to use it."
    : "";
  const migrationMessage = migrating ? (jobMessage ?? "").trim() : "";
  if (!migrationMessage) {
    const toTag = updatedTag === null ? "" : ` to ${updatedTag}`;
    return `${component} updated${toTag}.${reloadHint}`;
  }
  return migrationMessage.includes("Reload")
    ? migrationMessage
    : `${migrationMessage}${reloadHint}`;
}
