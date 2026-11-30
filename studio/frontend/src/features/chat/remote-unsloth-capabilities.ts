// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Per-connection capability handshake from a peer Unsloth instance (unslothai/unsloth#20442).
 *
 * A Remote Unsloth connection is not one provider with known behaviour: every saved
 * connection points at somebody else's machine, running some other build. So the answers
 * live per connection id rather than in the provider-type tables `external-providers.ts`
 * keeps for vendors we control. The vocabulary mirrors
 * `studio/backend/core/inference/remote_unsloth.py`; a name that is not in both lists is a
 * bug on one side, and unknown names survive as `unknownCapabilities` instead of being
 * guessed at.
 *
 * Tri-state everywhere: `null` means "this connection has never told us", which is *not* the
 * same as `false`. Callers keep their existing heuristic for `null` and only switch a control
 * off on an advertised `false` - otherwise an unreachable peer would grey out half the
 * composer, which is the silent degradation this whole feature exists to remove.
 */

/** Provider type for a remote Unsloth Studio/Desktop instance. Defined here so both this
 *  module and `external-providers.ts` can use it without importing each other. */
export const REMOTE_UNSLOTH_PROVIDER_TYPE = "unsloth_studio";

export function isRemoteUnslothProviderType(
  providerType: string | null | undefined,
): boolean {
  return providerType === REMOTE_UNSLOTH_PROVIDER_TYPE;
}

/** Mirrors REMOTE_CAPABILITIES in core/inference/remote_unsloth.py, same order. */
export const REMOTE_UNSLOTH_FLAGS = [
  "tools",
  "mcp",
  "sandbox",
  "rag",
  "deep_research",
  "compaction",
  "prompt_caching",
  "thinking_controls",
  "structured_output",
  "vision_input",
  "image_generation",
  "audio_speech",
  "audio_transcription",
  "embeddings",
] as const;

export type RemoteUnslothFlag = (typeof REMOTE_UNSLOTH_FLAGS)[number];

/** Labels for the capability read-out on a connection row; order is declaration order. */
export const REMOTE_UNSLOTH_FLAG_LABELS: Record<RemoteUnslothFlag, string> = {
  tools: "Studio tools",
  mcp: "MCP servers",
  sandbox: "Sandboxed code execution",
  rag: "RAG",
  deep_research: "Deep research",
  compaction: "Auto-compaction",
  prompt_caching: "Prompt caching",
  thinking_controls: "Thinking controls",
  structured_output: "Structured output",
  vision_input: "Image input",
  image_generation: "Image generation",
  audio_speech: "Text to speech",
  audio_transcription: "Transcription",
  embeddings: "Embeddings",
};

export type RemoteUnslothProbeStatus =
  | "advertised"
  | "no_handshake"
  | "unauthorized"
  | "unreachable";

const PROBE_STATUSES: readonly RemoteUnslothProbeStatus[] = [
  "advertised",
  "no_handshake",
  "unauthorized",
  "unreachable",
];

export interface RemoteUnslothCapabilities {
  /** `advertised` is the only status whose flags may drive a control. */
  status: RemoteUnslothProbeStatus;
  /** Date.now() of the probe, so the UI can say how old an answer is. */
  checkedAt: number;
  protocolVersion: number | null;
  instanceId: string;
  studioVersion: string;
  capabilities: Partial<Record<RemoteUnslothFlag, boolean>>;
  /** Endpoint availability as advertised; a missing key means "not reported". */
  endpoints: Record<string, boolean>;
  /** Advertised names this build has never heard of - visible, not dropped. */
  unknownCapabilities: string[];
}

/** Beyond this age a persisted answer is treated as never asked, so a peer that gained a
 *  feature after the last probe is not locked out until the next sync. */
export const REMOTE_UNSLOTH_CAPABILITY_MAX_AGE_MS = 24 * 60 * 60 * 1000;

const STORAGE_KEY = "unsloth_remote_unsloth_capabilities_v1";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

const records = new Map<string, RemoteUnslothCapabilities>();
let hydrated = false;
let version = 0;
const listeners = new Set<() => void>();

function notify(): void {
  version += 1;
  for (const listener of [...listeners]) listener();
}

export function subscribeRemoteUnslothCapabilities(
  listener: () => void,
): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** For `useSyncExternalStore`: changes whenever any connection's answer changes. */
export function remoteUnslothCapabilitiesVersion(): number {
  hydrate();
  return version;
}

function normalizeFlagMap(raw: unknown): Partial<Record<RemoteUnslothFlag, boolean>> {
  const out: Partial<Record<RemoteUnslothFlag, boolean>> = {};
  if (!raw || typeof raw !== "object") return out;
  for (const name of REMOTE_UNSLOTH_FLAGS) {
    const value = (raw as Record<string, unknown>)[name];
    if (typeof value === "boolean") out[name] = value;
  }
  return out;
}

function normalizeRecord(raw: unknown): RemoteUnslothCapabilities | null {
  if (!raw || typeof raw !== "object") return null;
  const row = raw as Record<string, unknown>;
  // Narrow through the known set rather than trusting the wire, so a newer peer's status word
  // reads as "no answer" instead of being acted on as one.
  const status = PROBE_STATUSES.find((candidate) => candidate === row.status);
  if (!status) return null;
  const endpoints: Record<string, boolean> = {};
  if (row.endpoints && typeof row.endpoints === "object") {
    for (const [path, value] of Object.entries(row.endpoints as Record<string, unknown>)) {
      if (typeof value === "boolean") endpoints[path] = value;
    }
  }
  const protocolVersion = row.protocolVersion;
  return {
    status,
    checkedAt:
      typeof row.checkedAt === "number" && Number.isFinite(row.checkedAt)
        ? row.checkedAt
        : 0,
    protocolVersion:
      typeof protocolVersion === "number" && !Number.isNaN(protocolVersion)
        ? protocolVersion
        : null,
    instanceId: typeof row.instanceId === "string" ? row.instanceId : "",
    studioVersion: typeof row.studioVersion === "string" ? row.studioVersion : "",
    capabilities: normalizeFlagMap(row.capabilities),
    endpoints,
    unknownCapabilities: Array.isArray(row.unknownCapabilities)
      ? row.unknownCapabilities.filter((name): name is string => typeof name === "string")
      : [],
  };
}

function hydrate(): void {
  if (hydrated || !canUseStorage()) return;
  hydrated = true;
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}") as unknown;
    if (!parsed || typeof parsed !== "object") return;
    const now = Date.now();
    for (const [connectionId, raw] of Object.entries(parsed as Record<string, unknown>)) {
      const record = normalizeRecord(raw);
      if (!record) continue;
      // A stale answer is worse than none: the peer may have gained the feature since.
      if (record.checkedAt > 0 && now - record.checkedAt > REMOTE_UNSLOTH_CAPABILITY_MAX_AGE_MS) {
        continue;
      }
      records.set(connectionId, record);
    }
  } catch {
    // Invalid browser state just means nothing is known yet; the next probe refills it.
  }
}

function persist(): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify(Object.fromEntries(records)),
    );
  } catch {
    // Storage failures stay session-only.
  }
}

/** Records what a connection answered. `null` forgets it, which reads as "never asked". */
export function setRemoteUnslothCapabilities(
  connectionId: string | null | undefined,
  record: RemoteUnslothCapabilities | null,
): boolean {
  if (!connectionId) return false;
  hydrate();
  const existing = records.get(connectionId);
  if (record === null) {
    if (!records.delete(connectionId)) return false;
  } else {
    records.set(connectionId, record);
  }
  persist();
  // A repeat of the same verdict must not re-render every composer on a poll.
  if (existing && record && sameVerdict(existing, record)) return false;
  notify();
  return true;
}

function sameVerdict(a: RemoteUnslothCapabilities, b: RemoteUnslothCapabilities): boolean {
  if (a.status !== b.status || a.checkedAt === 0 || b.checkedAt === 0) return false;
  return REMOTE_UNSLOTH_FLAGS.every(
    (name) => a.capabilities[name] === b.capabilities[name],
  );
}

export function remoteUnslothCapabilitiesFor(
  connectionId: string | null | undefined,
): RemoteUnslothCapabilities | null {
  if (!connectionId) return null;
  hydrate();
  const record = records.get(connectionId);
  if (!record) return null;
  // Checked on read, not only at hydrate: a tab left open for days must stop acting on an answer
  // that predates an update to the peer. The sync loop reads through here too, so an expired
  // record also means "go and ask again".
  if (
    record.checkedAt > 0 &&
    Date.now() - record.checkedAt > REMOTE_UNSLOTH_CAPABILITY_MAX_AGE_MS
  ) {
    records.delete(connectionId);
    persist();
    return null;
  }
  return record;
}

/**
 * Normalizes the backend probe body (`RemoteUnslothCapabilitiesResponse`) into a record.
 * Structural on purpose: this module stays free of the API layer so both the sync loop and
 * tests can feed it a plain object, and an unknown field shape reads as "nothing said".
 */
export function remoteUnslothRecordFromProbe(raw: {
  status?: unknown;
  checked_at?: unknown;
  protocol_version?: unknown;
  instance_id?: unknown;
  studio_version?: unknown;
  capabilities?: unknown;
  endpoints?: unknown;
  unknown_capabilities?: unknown;
} | null | undefined): RemoteUnslothCapabilities | null {
  if (!raw) return null;
  const record = normalizeRecord({
    status: raw.status,
    // The wire carries unix seconds; every age check here is Date.now() milliseconds. A value
    // already in ms (a cached body, a future backend) passes through rather than overflowing.
    checkedAt:
      typeof raw.checked_at === "number" && Number.isFinite(raw.checked_at)
        ? raw.checked_at < 1e11
          ? raw.checked_at * 1000
          : raw.checked_at
        : 0,
    protocolVersion: raw.protocol_version,
    instanceId: raw.instance_id,
    studioVersion: raw.studio_version,
    capabilities: raw.capabilities,
    endpoints: raw.endpoints,
    unknownCapabilities: raw.unknown_capabilities,
  });
  // A probe that never says when it ran cannot be aged out, so stamp the arrival time.
  return record && record.checkedAt === 0 ? { ...record, checkedAt: Date.now() } : record;
}

/** Drop answers for connections the user deleted, or a recreated id inherits them. */
export function pruneRemoteUnslothCapabilities(knownConnectionIds: Iterable<string>): void {
  hydrate();
  const known = new Set(knownConnectionIds);
  let removed = false;
  for (const connectionId of [...records.keys()]) {
    if (!known.has(connectionId)) {
      records.delete(connectionId);
      removed = true;
    }
  }
  if (removed) {
    persist();
    notify();
  }
}

/**
 * What one connection advertised for one flag: `true`/`false` when it said, `null` when it
 * has not answered (no probe, an older peer, a transport failure, or that flag missing from
 * its body). Only an `advertised` answer counts - `unreachable` must not read as "off".
 */
export function remoteUnslothFlag(
  connectionId: string | null | undefined,
  flag: RemoteUnslothFlag,
): boolean | null {
  const record = remoteUnslothCapabilitiesFor(connectionId);
  if (!record || record.status !== "advertised") return null;
  const value = record.capabilities[flag];
  return typeof value === "boolean" ? value : null;
}

/** Same answer, but scoped to Remote Unsloth: any other provider type reads as unknown so a
 *  single call site can stay provider-agnostic. */
export function remoteUnslothFlagFor(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
  flag: RemoteUnslothFlag,
): boolean | null {
  if (!isRemoteUnslothProviderType(providerType)) return null;
  return remoteUnslothFlag(connectionId, flag);
}

/** A control gate: whether to allow it, and the sentence that explains a refusal. */
export interface RemoteUnslothGate {
  /** `null` = this connection says nothing, so fall back to the provider's normal rules. */
  allowed: boolean | null;
  reason?: string;
}

function gateFor(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
  flag: RemoteUnslothFlag,
  refusal: string,
): RemoteUnslothGate {
  const allowed = remoteUnslothFlagFor(providerType, connectionId, flag);
  return allowed === false ? { allowed: false, reason: refusal } : { allowed };
}

/** Tool-calling through Studio's loop - gates Search, Tools, RAG and MCP for the chat. */
export function remoteUnslothToolsGate(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
): RemoteUnslothGate {
  return gateFor(
    providerType,
    connectionId,
    "tools",
    "This Unsloth instance does not run tool calls, so tools are off for it.",
  );
}

/** Thinking on/off and effort - gates the Think pill on this connection. */
export function remoteUnslothThinkingGate(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
): RemoteUnslothGate {
  return gateFor(
    providerType,
    connectionId,
    "thinking_controls",
    "This Unsloth instance does not accept thinking controls.",
  );
}

/** Whether the peer accepts image parts at all - gates attachments for its models. */
export function remoteUnslothVisionGate(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
): RemoteUnslothGate {
  return gateFor(
    providerType,
    connectionId,
    "vision_input",
    "This Unsloth instance does not accept image input.",
  );
}

/**
 * Image generation on the peer. Reported for the read-out; a remote generation path is not
 * wired yet, so an advertised `true` must not light the pill up - only `false` is acted on.
 */
export function remoteUnslothImageGenerationGate(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
): RemoteUnslothGate {
  return gateFor(
    providerType,
    connectionId,
    "image_generation",
    "This Unsloth instance does not generate images.",
  );
}

/** Deep research runs on the instance that answers; off here means the menu item is refused. */
export function remoteUnslothDeepResearchGate(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
): RemoteUnslothGate {
  return gateFor(
    providerType,
    connectionId,
    "deep_research",
    "This Unsloth instance does not run deep research.",
  );
}

/**
 * MCP servers for a chat on this connection. Studio runs its own MCP servers locally, so the
 * peer's `mcp` flag is an observation about that machine, not a gate: what has to hold here is
 * that the peer accepts tool calls at all. Kept as its own helper so the distinction is
 * written down where somebody will later try to "fix" it.
 */
export function remoteUnslothMcpGate(
  providerType: string | null | undefined,
  connectionId: string | null | undefined,
): RemoteUnslothGate {
  return gateFor(
    providerType,
    connectionId,
    "tools",
    "This Unsloth instance does not run tool calls, so MCP tools cannot reach it.",
  );
}

/** True when we have any usable answer at all - drives the "capabilities detected" read-out. */
export function remoteUnslothHandshakeSeen(
  connectionId: string | null | undefined,
): boolean {
  return remoteUnslothCapabilitiesFor(connectionId)?.status === "advertised";
}

/** Flags advertised as true, in declaration order - the compact badge list. */
export function remoteUnslothAdvertisedFlags(
  connectionId: string | null | undefined,
): RemoteUnslothFlag[] {
  const record = remoteUnslothCapabilitiesFor(connectionId);
  if (!record || record.status !== "advertised") return [];
  return REMOTE_UNSLOTH_FLAGS.filter((name) => record.capabilities[name] === true);
}
