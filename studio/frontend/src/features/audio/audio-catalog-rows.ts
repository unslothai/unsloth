// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Relative imports only, for node --test.

import type { ModelOption } from "../model-picker/components/model-selector/types.ts";
import {
  AUDIO_CPP_MODELS,
  AUDIO_CPP_REPO,
  AUDIO_CPP_UNOFFERED_FOLDERS,
  SEPARATION_GOAL_LABELS,
  type SeparationGoal,
  audioCppDisplayName,
  isAudioCppFolderId,
} from "./audio-cpp-catalog.ts";

export type AudioCatalogStatus =
  | "supported"
  | "community"
  | "experimental"
  | "testing"
  | "wip";

export interface AudioCatalogRow {
  id: string;
  repo_id: string;
  folder: string;
  source: "umbrella" | "community";
  display_name: string;
  family: string | null;
  task: string;
  separation_goal?: SeparationGoal | null;
  workflows: readonly string[];
  tools: Readonly<Record<string, string>>;
  sings?: boolean | null;
  description: string | null;
  languages: readonly string[] | null;
  status: AudioCatalogStatus | null;
  size_bytes: number | null;
  estimated_resident_gb?: number | null;
  smallest_estimated_resident_gb?: number | null;
  downloaded: boolean;
  downloaded_tools?: readonly string[];
  unsupported_reason: string | null;
  downloads?: number | null;
  likes?: number | null;
  last_modified?: string | null;
  gated?: boolean;
}

export interface AudioSearchResponse {
  models: AudioCatalogRow[];
  pending: number;
  complete?: boolean;
}

export interface AudioCatalogResponse {
  source: "hub" | "saved" | "cache";
  fetched_at: number;
  runtime_specs: boolean;
  models: AudioCatalogRow[];
}

export type AudioCatalogEntry = AudioCatalogRow & { supported: boolean };

const isOffered = (row: AudioCatalogRow) =>
  row.unsupported_reason == null && Object.keys(row.tools).length > 0;

export function catalogById(
  rows: readonly AudioCatalogRow[],
): Map<string, AudioCatalogEntry> {
  const map = new Map<string, AudioCatalogEntry>();
  for (const row of rows) {
    map.set(row.id.trim().toLowerCase(), {
      ...row,
      supported: isOffered(row),
    });
  }
  return map;
}

export function catalogWithFound(
  catalog: ReadonlyMap<string, AudioCatalogEntry>,
  ...found: ReadonlyMap<string, AudioCatalogEntry>[]
): ReadonlyMap<string, AudioCatalogEntry> {
  if (found.every((byId) => byId.size === 0)) return catalog;
  const all = new Map(found.flatMap((byId) => [...byId]));
  for (const [id, row] of catalog) {
    const whole = all.get(id);
    all.set(
      id,
      whole?.supported && row.supported
        ? { ...row, tools: { ...whole.tools, ...row.tools } }
        : whole?.supported
          ? { ...whole, downloaded: row.downloaded, downloaded_tools: row.downloaded_tools }
          : row,
    );
  }
  return all;
}

const STATUS_ORDER: readonly string[] = [
  "supported",
  "community",
  "testing",
  "experimental",
  "wip",
];

function statusRank(status: string | null): number {
  const index = STATUS_ORDER.indexOf(status ?? "supported");
  return index < 0 ? STATUS_ORDER.length : index;
}

const SEED_FOLDERS = new Set(
  AUDIO_CPP_MODELS.filter((m) => isAudioCppFolderId(m.id)).map((m) =>
    audioCppDisplayName(m.id),
  ),
);
const SEED_IDS = new Set(AUDIO_CPP_MODELS.map((m) => m.id.toLowerCase()));

/** With runtimeSpecs the backend's verdict wins over the static unoffered list. */
export function catalogMoreRows(
  rows: readonly AudioCatalogRow[],
  runtimeSpecs = false,
): AudioCatalogRow[] {
  return rows
    .filter(isOffered)
    .filter((row) =>
      row.source === "community"
        ? !SEED_IDS.has(row.id.toLowerCase())
        : !SEED_FOLDERS.has(row.folder) &&
          (runtimeSpecs ||
            !Object.hasOwn(AUDIO_CPP_UNOFFERED_FOLDERS, row.folder)),
    )
    .sort(
      (a, b) =>
        statusRank(a.status) - statusRank(b.status) ||
        a.display_name.localeCompare(b.display_name),
    );
}

export function catalogModelOption(row: AudioCatalogRow): ModelOption & {
  sizeBytes: number | null;
  estimatedResidentGb: number | null;
  smallestResidentGb: number | null;
} {
  // Folder or full id: two repos can share a display or repo name.
  const name = row.folder || row.id;
  const about = audioRowDescription(row);
  return {
    id: row.id,
    name,
    isGguf: true,
    description:
      row.display_name && row.display_name !== name
        ? [row.display_name, about].filter(Boolean).join(" · ")
        : about,
    sizeBytes: row.size_bytes,
    estimatedResidentGb: row.estimated_resident_gb ?? null,
    smallestResidentGb: row.smallest_estimated_resident_gb ?? null,
  };
}

const WORKFLOW_LABELS: Readonly<Record<string, string>> = {
  speak: "Speech",
  clone: "Copied voice",
  edit: "Edit words",
  convert: "Change voice",
  music: "Music",
  separate: "Clean & split",
  transcribe: "Transcribe",
};

const STATUS_LABELS: Readonly<Record<string, string>> = {
  community: "Community",
  testing: "Testing",
  experimental: "Experimental",
  wip: "Work in progress",
};

let languageNames: Intl.DisplayNames | null | undefined;

function languageName(code: string): string {
  if (languageNames === undefined) {
    try {
      languageNames = new Intl.DisplayNames(["en"], { type: "language" });
    } catch {
      languageNames = null;
    }
  }
  try {
    const name = languageNames?.of(code);
    if (name && name.toLowerCase() !== code.toLowerCase()) return name;
  } catch {
    // Not a valid BCP 47 tag; show the code.
  }
  return code.toUpperCase();
}

const shortCount = (n: number) =>
  Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n);

export function searchModelOption(row: AudioCatalogRow) {
  const option = catalogModelOption(row);
  const facts = [
    option.description,
    row.downloads ? `${shortCount(row.downloads)} downloads` : null,
    row.gated ? "Needs access on Hugging Face" : null,
  ];
  return { ...option, group: "Community", description: facts.filter(Boolean).join(" · ") };
}

export function audioRowDescription(row: AudioCatalogRow): string {
  const parts: string[] = [];
  const pages = row.workflows.map((w) => WORKFLOW_LABELS[w]).filter(Boolean);
  if (pages.length > 0) parts.push(pages.join(", "));
  if (row.separation_goal) parts.push(SEPARATION_GOAL_LABELS[row.separation_goal]);
  const codes = (row.languages ?? []).filter(
    (code) => code && code.toLowerCase() !== "auto",
  );
  if (codes.length > 0) {
    const names = codes.slice(0, 3).map(languageName).join(", ");
    parts.push(codes.length > 3 ? `${names} +${codes.length - 3}` : names);
  }
  const status = row.status ? STATUS_LABELS[row.status] : undefined;
  if (status) parts.push(status);
  return parts.join(" · ");
}

/** A folder in neither list only warns; a stale UNOFFERED entry fails. */
export function umbrellaFolderFindings(
  folders: ReadonlySet<string>,
  seedFolders: ReadonlySet<string> = SEED_FOLDERS,
  unoffered: Readonly<Record<string, string>> = AUDIO_CPP_UNOFFERED_FOLDERS,
): { warnings: string[]; failures: string[] } {
  const warnings: string[] = [];
  const failures: string[] = [];
  for (const folder of folders) {
    if (!seedFolders.has(folder) && !Object.hasOwn(unoffered, folder)) {
      warnings.push(
        `${AUDIO_CPP_REPO}: '${folder}/' is not in the bundled seed; Unsloth lists it from /api/inference/audio/catalog`,
      );
    }
  }
  for (const folder of Object.keys(unoffered)) {
    if (!folders.has(folder)) {
      failures.push(
        `${AUDIO_CPP_REPO}: AUDIO_CPP_UNOFFERED_FOLDERS lists '${folder}', which the repo no longer has`,
      );
    }
  }
  return { warnings, failures };
}

export interface AudioCatalogSnapshot {
  rows: readonly AudioCatalogRow[];
  byId: ReadonlyMap<string, AudioCatalogEntry>;
  source: AudioCatalogResponse["source"] | "static";
  runtimeSpecs: boolean;
}

const STATIC_SNAPSHOT: AudioCatalogSnapshot = {
  rows: [],
  byId: new Map(),
  source: "static",
  runtimeSpecs: false,
};

export function createAudioCatalogStore(
  fetchCatalog: () => Promise<AudioCatalogResponse>,
  { ttlMs = 300_000, retryMs = 30_000, now = () => Date.now() } = {},
) {
  let snapshot = STATIC_SNAPSHOT;
  let nextFetchAt = 0;
  let inflight: Promise<void> | null = null;
  let outdated = false;
  const listeners = new Set<() => void>();
  return {
    subscribe(listener: () => void): () => void {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getSnapshot: (): AudioCatalogSnapshot => snapshot,
    refresh(changed = false): Promise<void> {
      if (inflight) {
        outdated ||= changed;
        return inflight;
      }
      if (!changed && now() < nextFetchAt) return Promise.resolve();
      inflight = fetchCatalog()
        .then((response) => {
          const rows = Array.isArray(response?.models) ? response.models : [];
          snapshot = {
            rows,
            byId: catalogById(rows),
            source: response.source,
            runtimeSpecs: response.runtime_specs === true,
          };
          // Non-hub answers are degraded, so they are re-asked sooner.
          nextFetchAt = now() + (response.source === "hub" ? ttlMs : retryMs);
          for (const listener of listeners) listener();
        })
        .catch(() => {
          nextFetchAt = now() + retryMs;
        })
        .finally(() => {
          inflight = null;
          if (!outdated) return;
          outdated = false;
          return this.refresh(true);
        });
      return inflight;
    },
  };
}

export interface AudioSearchSnapshot {
  rows: readonly AudioCatalogRow[];
  /** For a list with other rows below these: all at once, or at most every SETTLE_MS. */
  settledRows: readonly AudioCatalogRow[];
  byId: ReadonlyMap<string, AudioCatalogEntry>;
  searching: boolean;
  error: string | null;
}

// One answer takes about a second while Hugging Face is still read: 150 seconds in all.
const SEARCH_ROUNDS = 120;
const SEARCH_PAUSE_MS = 250;
const SETTLE_MS = 6000;

export function createAudioSearchStore(
  fetchSearch: (query: string) => Promise<AudioSearchResponse>,
) {
  let snapshot: AudioSearchSnapshot = {
    rows: [],
    settledRows: [],
    byId: new Map(),
    searching: false,
    error: null,
  };
  let last: string | null = null;
  let answeredAt = 0;
  let asked = 0;
  const listeners = new Set<() => void>();
  const show = (next: Partial<AudioSearchSnapshot>) => {
    snapshot = { ...snapshot, ...next };
    for (const listener of listeners) listener();
  };
  return {
    subscribe(listener: () => void): () => void {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getSnapshot: (): AudioSearchSnapshot => snapshot,
    async search(text: string): Promise<void> {
      const query = text.trim().toLowerCase();
      const same = last === query;
      if (same && (snapshot.searching || Date.now() - answeredAt < 300_000)) return;
      const turn = ++asked;
      last = query;
      show({ searching: true, error: null, ...(same ? {} : { rows: [], settledRows: [] }) });
      try {
        let whole = false;
        let settledAt = Date.now();
        for (let round = 0; round < SEARCH_ROUNDS; round += 1) {
          const { models, pending, complete } = await fetchSearch(query);
          if (turn !== asked) return;
          whole = pending === 0 && complete !== false;
          const settled = pending === 0 || Date.now() - settledAt >= SETTLE_MS;
          if (settled) settledAt = Date.now();
          show({
            // A repeated search must not shorten the list while it is read again.
            rows: settled || models.length >= snapshot.rows.length ? models : snapshot.rows,
            ...(settled ? { settledRows: models } : {}),
            byId: new Map([...snapshot.byId, ...catalogById(models)]),
            searching: pending > 0,
          });
          if (pending === 0) break;
          await new Promise((done) => setTimeout(done, SEARCH_PAUSE_MS));
          if (turn !== asked) return;
        }
        answeredAt = whole ? Date.now() : 0;
        show({ searching: false, settledRows: snapshot.rows });
      } catch (error) {
        if (turn !== asked) return;
        last = null;
        show({
          searching: false,
          settledRows: snapshot.rows,
          error: error instanceof Error ? error.message : "Could not search Hugging Face.",
        });
      }
    },
  };
}
