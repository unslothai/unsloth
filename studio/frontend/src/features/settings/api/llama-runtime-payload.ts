// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface RuntimeOption {
  id: string;
  label: string;
  kind: "default" | "local" | "managed";
  availability: "default" | "registered" | "blocked";
  approvalGeneration?: number;
  build?: number | null;
}
export interface RuntimeOptions {
  options: RuntimeOption[];
  registryUnavailable: boolean;
}
export interface RuntimeProfile extends RuntimeOption {
  path: string;
  relativeExecutable: string;
  validatedAt: string;
}
export interface RuntimeProfiles {
  revision: number;
  profiles: RuntimeProfile[];
}
export interface RuntimeCatalogRow {
  distribution_id: string;
  name: string;
  publisher: string;
  homepage: string;
  license: string;
  format_notes: string[];
  status: string;
  reason: string;
  release_key?: string;
  tag?: string;
  platform?: string;
  architecture?: string;
  accelerator?: string;
  download_bytes?: number;
  expanded_bytes?: number;
  affected_job_ids?: string[];
  active_profile_ids?: string[];
}
export interface ManagedInstance {
  instance_id: string;
  release_key: string;
  distribution_id: string;
  available: boolean;
}
export interface ManagedRuntimeProfile {
  profile_id: string;
  label: string;
  generation: number;
  active: ManagedInstance;
  history: ManagedInstance[];
  affected_job_ids: string[];
}
export interface RuntimeInstallJob {
  job_id: string;
  action: string;
  label: string | null;
  phase: string;
  sequence: number;
  cancel_requested: boolean;
  approval_reference?: string;
  review?: {
    canonical_root: string;
    relative_executable: string;
    bundle_digest: string;
  };
  result?: Record<string, unknown> | null;
}
export interface RuntimeCatalog {
  catalog_version: number;
  revision: number;
  rows: RuntimeCatalogRow[];
  profiles: ManagedRuntimeProfile[];
  jobs: RuntimeInstallJob[];
}
export const RUNTIME_ID_PATTERN =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
export function isRuntimeId(value: unknown): value is string {
  return (
    typeof value === "string" &&
    (value === "default" || RUNTIME_ID_PATTERN.test(value))
  );
}
function record(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Invalid runtime settings response");
  }
  return value as Record<string, unknown>;
}
function array(value: unknown): unknown[] {
  if (!Array.isArray(value)) {
    throw new Error("Invalid runtime settings list");
  }
  return value;
}
function string(value: unknown): string {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error("Invalid runtime settings value");
  }
  return value;
}
function number(value: unknown): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error("Invalid runtime settings number");
  }
  return value;
}
function id(value: unknown): string {
  if (!isRuntimeId(value)) {
    throw new Error("Invalid runtime profile identifier");
  }
  return value;
}
function option(value: unknown): RuntimeOption {
  const v = record(value);
  const key = id(v.id);
  const kind = v.kind;
  const availability = v.availability;
  if (
    key === "default"
      ? kind !== "default" || availability !== "default"
      : (kind !== "local" && kind !== "managed") ||
        (availability !== "registered" && availability !== "blocked")
  ) {
    throw new Error("Invalid runtime option");
  }
  return {
    id: key,
    label: string(v.label),
    kind: kind as RuntimeOption["kind"],
    availability: availability as RuntimeOption["availability"],
    ...(v.approval_generation === undefined
      ? {}
      : { approvalGeneration: number(v.approval_generation) }),
    ...(v.build == null ? {} : { build: number(v.build) }),
  };
}
function unique(rows: RuntimeOption[]): void {
  if (new Set(rows.map((row) => row.id)).size !== rows.length) {
    throw new Error("Duplicate runtime identifier");
  }
}
export function parseRuntimeOptions(value: unknown): RuntimeOptions {
  const v = record(value);
  const options = array(v.options).map(option);
  unique(options);
  if (
    !options.some((row) => row.id === "default") ||
    typeof v.registry_unavailable !== "boolean"
  ) {
    throw new Error("Invalid Default runtime option");
  }
  return { options, registryUnavailable: v.registry_unavailable };
}
export function parseRuntimeProfiles(value: unknown): RuntimeProfiles {
  const v = record(value);
  const profiles = array(v.profiles).map((row) => {
    const r = record(row);
    const base = option(r);
    if (base.id === "default") {
      throw new Error("Default is not a registered profile");
    }
    return {
      ...base,
      path: string(r.path),
      relativeExecutable: string(r.relative_executable),
      validatedAt: string(r.validated_at),
    };
  });
  unique(profiles);
  return { revision: number(v.revision), profiles };
}
export function runtimeChoicesForSelection(
  options: RuntimeOption[],
  selected: string | undefined,
  unavailableLabel: string,
): RuntimeOption[] {
  if (!selected || options.some((row) => row.id === selected)) {
    return options;
  }
  // Never erase a saved profile because an approval is stale or the registry is unavailable.
  if (!isRuntimeId(selected) && selected !== "unavailable") {
    throw new Error("Invalid saved runtime identifier");
  }
  return [
    ...options,
    {
      id: selected,
      label: unavailableLabel,
      kind: "local",
      availability: "blocked",
    },
  ];
}
export function catalogRowCanInstall(row: RuntimeCatalogRow): boolean {
  return (
    (row.status === "eligible" ||
      row.status === "awaiting_device_validation") &&
    typeof row.release_key === "string" &&
    !!row.release_key &&
    Number.isSafeInteger(row.download_bytes) &&
    (row.download_bytes ?? 0) > 0 &&
    Number.isSafeInteger(row.expanded_bytes) &&
    (row.expanded_bytes ?? 0) > 0 &&
    Array.isArray(row.affected_job_ids) &&
    row.affected_job_ids.length === 0
  );
}
export function runtimeJobIsTerminal(job: RuntimeInstallJob): boolean {
  return ["installed", "failed", "cancelled"].includes(job.phase);
}
export function runtimeJobCanApprove(job: RuntimeInstallJob): boolean {
  return (
    job.phase === "awaiting_approval" &&
    !job.cancel_requested &&
    typeof job.approval_reference === "string" &&
    !!job.approval_reference &&
    typeof job.review?.canonical_root === "string" &&
    !!job.review.canonical_root &&
    typeof job.review?.relative_executable === "string" &&
    !!job.review.relative_executable &&
    /^[a-f0-9]{64}$/.test(job.review.bundle_digest)
  );
}
export function parseRuntimeJob(value: unknown): RuntimeInstallJob {
  const v = record(value);
  const phase = string(v.phase);
  if (
    ![
      "confirmed",
      "downloading",
      "verifying",
      "extracting",
      "staged",
      "awaiting_approval",
      "validating",
      "committing",
      "installed",
      "failed",
      "cancelled",
    ].includes(phase) ||
    typeof v.cancel_requested !== "boolean"
  ) {
    throw new Error("Invalid runtime installation status");
  }
  const review = v.review ? record(v.review) : null;
  return {
    job_id: id(v.job_id),
    action: string(v.action),
    label: typeof v.label === "string" ? v.label : null,
    phase,
    sequence: number(v.sequence),
    cancel_requested: v.cancel_requested,
    ...(typeof v.approval_reference === "string"
      ? { approval_reference: v.approval_reference }
      : {}),
    ...(review
      ? {
          review: {
            canonical_root: string(review.canonical_root),
            relative_executable: string(review.relative_executable),
            bundle_digest: string(review.bundle_digest),
          },
        }
      : {}),
    result: v.result ? record(v.result) : null,
  };
}
export function parseRuntimeCatalog(value: unknown): RuntimeCatalog {
  const v = record(value);
  const rows = array(v.rows).map((row) => {
    const r = record(row);
    const result: RuntimeCatalogRow = {
      distribution_id: string(r.distribution_id),
      name: string(r.name),
      publisher: string(r.publisher),
      homepage: string(r.homepage),
      license: string(r.license),
      format_notes: array(r.format_notes).map(string),
      status: string(r.status),
      reason: string(r.reason),
      affected_job_ids: array(r.affected_job_ids).map(id),
      active_profile_ids: array(r.active_profile_ids).map(id),
    };
    for (const key of [
      "release_key",
      "tag",
      "platform",
      "architecture",
      "accelerator",
    ] as const) {
      if (typeof r[key] === "string") {
        result[key] = r[key];
      }
    }
    for (const key of ["download_bytes", "expanded_bytes"] as const) {
      if (r[key] !== undefined) {
        result[key] = number(r[key]);
      }
    }
    return result;
  });
  const instance = (value: unknown): ManagedInstance => {
    const r = record(value);
    return {
      instance_id: id(r.instance_id),
      release_key: string(r.release_key),
      distribution_id: string(r.distribution_id),
      available: r.available === true,
    };
  };
  const profiles = array(v.profiles).map((value) => {
    const r = record(value);
    return {
      profile_id: id(r.profile_id),
      label: string(r.label),
      generation: number(r.generation),
      active: instance(r.active),
      history: array(r.history).map(instance),
      affected_job_ids: array(r.affected_job_ids).map(id),
    };
  });
  return {
    catalog_version: number(v.catalog_version),
    revision: number(v.revision),
    rows,
    profiles,
    jobs: array(v.jobs).map(parseRuntimeJob),
  };
}

/** Only selected-runtime ordinals, never physical GPU capacity or child output. */
export interface RuntimeDeviceInventory {
  id: string;
  revision: string;
  indexKind: "vulkan" | null;
  ordinals: number[];
  availability: "verified" | "mapping_unverified" | "probe_unavailable";
}
export function parseRuntimeDeviceInventory(
  value: unknown, expectedId: string, expectedRevision: string,
): RuntimeDeviceInventory {
  const v = record(value);
  if (!isRuntimeId(expectedId) || expectedId === "default" ||
      !/^[a-f0-9]{64}$/.test(expectedRevision) ||
      v.llama_runtime_id !== expectedId || v.llama_runtime_revision !== expectedRevision) {
    throw new Error("Selected runtime changed");
  }
  const ordinals = array(v.ordinals).map(number);
  if (ordinals.length > 256 || new Set(ordinals).size !== ordinals.length ||
      ordinals.some((ordinal) => ordinal > 65535)) {
    throw new Error("Invalid selected runtime device inventory");
  }
  const availability = v.availability;
  if (availability === "verified" && v.index_kind === "vulkan") {
    return {id: expectedId, revision: expectedRevision, indexKind: "vulkan", ordinals, availability};
  }
  if ((availability === "mapping_unverified" || availability === "probe_unavailable") &&
      v.index_kind === null && ordinals.length === 0) {
    return {id: expectedId, revision: expectedRevision, indexKind: null, ordinals, availability};
  }
  throw new Error("Invalid selected runtime device inventory");
}

/** A saved pin remains untouched until the user explicitly chooses another one. */
export function selectedRuntimePinForInventory(
  inventory: RuntimeDeviceInventory | null,
  ids: number[] | null | undefined,
  kind: string | null | undefined,
): number[] | null {
  if (!inventory || inventory.availability !== "verified" || kind !== inventory.indexKind ||
      !ids?.length || new Set(ids).size !== ids.length ||
      ids.some((ordinal) => !inventory.ordinals.includes(ordinal))) return null;
  return ids;
}


/** GPU ordinal equality across different executables does not establish device identity. */
export function runtimeSwitchNeedsGpuReset(
  previous: string | undefined,
  next: string,
  ids?: readonly number[] | null,
  split?: readonly number[] | null,
): boolean {
  return (previous ?? "default") !== next && Boolean(ids?.length || split?.length);
}
