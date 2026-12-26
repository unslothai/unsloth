// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const LLAMA_BACKENDS = [
  "auto",
  "cpu",
  "cuda",
  "rocm",
  "vulkan",
] as const;
export type LlamaBackend = (typeof LLAMA_BACKENDS)[number];

export type LlamaEffectiveBackend = Exclude<LlamaBackend, "auto"> | "metal";

export function isLlamaBackend(value: unknown): value is LlamaBackend {
  return (
    typeof value === "string" &&
    (LLAMA_BACKENDS as readonly string[]).includes(value)
  );
}

export interface LlamaBackendOption {
  backend: LlamaBackend;
  available: boolean;
  unavailableReason: string | null;
  unavailableHint: string | null;
  /** An unavailable backend that applies to this host is greyed, not hidden. */
  appliesToHost: boolean;
  resolvedBackend: LlamaEffectiveBackend | null;
  releaseTag: string | null;
  downloadSizeBytes: number | null;
}

export interface LlamaBackendJob {
  state: "idle" | "running" | "success" | "error";
  operation: "update" | "switch" | null;
  requestedBackend: LlamaBackend | null;
  message: string;
  error: string | null;
  progress: number | null;
  reloadRequired: boolean | null;
  startedAt: string | null;
  finishedAt: string | null;
}

export interface LlamaBackendStatus {
  supported: boolean;
  reason: string | null;
  envBackend: LlamaBackend | null;
  backend: LlamaEffectiveBackend | null;
  /** Null when this client does not recognize the recorded choice. */
  backendRequest: LlamaBackend | null;
  selectionApplied: boolean;
  installedTag: string | null;
  options: LlamaBackendOption[];
  job: LlamaBackendJob;
}

export interface LlamaBackendSwitchStarted {
  started: boolean;
  reason: string | null;
  message: string | null;
  job: LlamaBackendJob;
}

type ApiObject = Record<string, unknown>;

function asString(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

export function parseLlamaBackendJob(value: unknown): LlamaBackendJob {
  const job = (value ?? {}) as ApiObject;
  const state = job.state;
  return {
    state:
      state === "running" || state === "success" || state === "error"
        ? state
        : "idle",
    operation:
      job.operation === "update" || job.operation === "switch"
        ? job.operation
        : null,
    requestedBackend: isLlamaBackend(job.requested_backend)
      ? job.requested_backend
      : null,
    message: typeof job.message === "string" ? job.message : "",
    error: asString(job.error),
    progress: typeof job.progress === "number" ? job.progress : null,
    reloadRequired:
      typeof job.reload_required === "boolean" ? job.reload_required : null,
    startedAt: asString(job.started_at),
    finishedAt: asString(job.finished_at),
  };
}

function parseOption(value: unknown): LlamaBackendOption | null {
  const option = (value ?? {}) as ApiObject;
  if (!isLlamaBackend(option.backend)) {
    return null;
  }
  return {
    backend: option.backend,
    available: option.available === true,
    unavailableReason: asString(option.unavailable_reason),
    unavailableHint: asString(option.unavailable_hint),
    appliesToHost: option.applies_to_host === true,
    resolvedBackend:
      (asString(option.resolved_backend) as LlamaEffectiveBackend | null) ??
      null,
    releaseTag: asString(option.release_tag),
    downloadSizeBytes:
      typeof option.download_size_bytes === "number"
        ? option.download_size_bytes
        : null,
  };
}

export function parseLlamaBackendStatus(value: unknown): LlamaBackendStatus {
  const payload = (value ?? {}) as ApiObject;
  const options = Array.isArray(payload.options) ? payload.options : [];
  return {
    supported: payload.supported === true,
    reason: asString(payload.reason),
    envBackend: isLlamaBackend(payload.env_backend)
      ? payload.env_backend
      : null,
    backend:
      (asString(payload.backend) as LlamaEffectiveBackend | null) ?? null,
    backendRequest: isLlamaBackend(payload.backend_request)
      ? payload.backend_request
      : null,
    selectionApplied: payload.selection_applied !== false,
    installedTag: asString(payload.installed_tag),
    options: options
      .map(parseOption)
      .filter((option): option is LlamaBackendOption => option !== null),
    job: parseLlamaBackendJob(payload.job),
  };
}

export function llamaBackendSelectionNeedsApply(
  status: LlamaBackendStatus | null,
  selected: LlamaBackend | null,
): boolean {
  // A null backendRequest came from a newer Unsloth; picking over it replaces it.
  const requested = selected ?? status?.backendRequest ?? null;
  if (!status || requested === null) {
    return false;
  }
  return requested !== status.backendRequest || !status.selectionApplied;
}

export function parseLlamaBackendSwitchStarted(
  value: unknown,
): LlamaBackendSwitchStarted {
  const payload = (value ?? {}) as ApiObject;
  return {
    started: payload.started === true,
    reason: asString(payload.reason),
    message: asString(payload.message),
    job: parseLlamaBackendJob(payload.job),
  };
}

/** A Select whose value has no item renders blank. */
export function visibleLlamaBackendOptions(
  status: LlamaBackendStatus | null,
  selected: LlamaBackend | null,
): LlamaBackendOption[] {
  if (!status) {
    return [];
  }
  const visible = status.options.filter(
    (option) =>
      option.available || option.appliesToHost || option.backend === selected,
  );
  if (selected && !visible.some((option) => option.backend === selected)) {
    visible.push({
      backend: selected,
      available: false,
      unavailableReason: null,
      unavailableHint: null,
      appliesToHost: false,
      resolvedBackend: selected === "auto" ? status.backend : null,
      releaseTag: null,
      downloadSizeBytes: null,
    });
  }
  return visible;
}

const UNAVAILABLE_REASONS = {
  rocm_not_installed: "rocmNotInstalled",
  rocm_no_access: "rocmNoAccess",
  other_release: "otherRelease",
  error: "checkFailed",
} as const;

export type LlamaBackendUnavailableKey =
  | (typeof UNAVAILABLE_REASONS)[keyof typeof UNAVAILABLE_REASONS]
  | "noBuild";

export function llamaBackendUnavailableKey(
  option: LlamaBackendOption,
): LlamaBackendUnavailableKey | null {
  // No reason means never diagnosed.
  const reason = option.unavailableReason;
  if (option.available || reason === null) {
    return null;
  }
  return Object.hasOwn(UNAVAILABLE_REASONS, reason)
    ? UNAVAILABLE_REASONS[reason as keyof typeof UNAVAILABLE_REASONS]
    : "noBuild";
}
