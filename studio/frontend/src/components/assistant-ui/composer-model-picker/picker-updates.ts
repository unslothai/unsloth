// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const STORAGE_KEY = "unsloth_composer_picker_known_updates";
const TTL_MS = 24 * 60 * 60 * 1000;
const RECHECK_MS = 6 * 60 * 60 * 1000;
const STORAGE_LIMIT = 100;
const BACKGROUND_SCAN_GAP_MS = 1500;

type StorageAccess = Pick<Storage, "getItem" | "setItem">;
type UpdateAnswer = { quants: ReadonlySet<string>; at: number };
type Answers = ReadonlyMap<string, UpdateAnswer>;

interface VariantUpdate {
  quant: string;
  downloaded?: boolean;
  update_available?: boolean;
}

export const WHOLE_CHECKPOINT = "";

type StoredUpdate = {
  quant: string;
  filename: string;
  size_bytes: number;
  downloaded: true;
  update_available: true;
};
const NO_STORED_UPDATES: StoredUpdate[] = [];

/** Folder names come back lowercased. */
export function storedUpdates(
  answer: UpdateAnswer | undefined,
  sizeBytes = 0,
): StoredUpdate[] {
  if (!answer?.quants.size) {
    return NO_STORED_UPDATES; // stable, so memoized rows without an answer do not re-render
  }
  return [...answer.quants].map((quant) => ({
    quant,
    filename: "",
    size_bytes: quant === WHOLE_CHECKPOINT ? sizeBytes : 0,
    downloaded: true,
    update_available: true,
  }));
}

function repoKey(repoId: string): string {
  return `gguf:${repoId.trim().toLowerCase()}`;
}

function readAnswers(storage: StorageAccess, cutoff: number): Answers {
  const answers = new Map<string, UpdateAnswer>();
  try {
    const raw: unknown = JSON.parse(storage.getItem(STORAGE_KEY) ?? "{}");
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      return answers;
    }
    for (const [key, entry] of Object.entries(raw)) {
      const { at, quants } = (entry ?? {}) as {
        at?: unknown;
        quants?: unknown;
      };
      if (typeof at === "number" && at > cutoff && Array.isArray(quants)) {
        answers.set(key.toLowerCase(), {
          at,
          quants: new Set(
            quants.filter((q): q is string => typeof q === "string"),
          ),
        });
      }
    }
  } catch {
    // Storage blocked or unreadable.
  }
  return answers;
}

export function applyPickerUpdates<T extends VariantUpdate>(
  variants: T[],
  answer: UpdateAnswer | undefined,
): T[] {
  let next: T[] | undefined;
  for (const [index, variant] of variants.entries()) {
    const available = Boolean(
      variant.downloaded && answer?.quants.has(variant.quant.toLowerCase()),
    );
    if (Boolean(variant.update_available) !== available) {
      next ??= variants.slice();
      next[index] = { ...variant, update_available: available };
    }
  }
  return next ?? variants;
}

export function pickerRowUpdates<T extends VariantUpdate>(
  variants: readonly T[],
  pinned: T | null | undefined,
): T[] {
  const visible = pinned === undefined ? variants : pinned ? [pinned] : [];
  return visible.filter((variant) => variant.update_available);
}

/** The rows that carry the Update tag; a partial copy is tagged Partial instead. */
export function rowsWithUpdates<T extends { partial?: boolean }>(
  rows: readonly T[],
  candidatesOf: (row: T) => readonly VariantUpdate[],
): T[] {
  return rows.filter(
    (row) =>
      !row.partial && pickerRowUpdates(candidatesOf(row), undefined).length > 0,
  );
}

export function createPickerUpdates(
  storage: StorageAccess = {
    getItem: (key) => localStorage.getItem(key),
    setItem: (key, value) => localStorage.setItem(key, value),
  },
  now = Date.now,
) {
  let snapshot = {
    answers: readAnswers(storage, now() - TTL_MS),
    scanVersion: 0,
  };
  const listeners = new Set<() => void>();
  const inFlight = new Set<string>();
  const failed = new Set<string>();
  const generations = new Map<string, number>();
  let readTail: Promise<unknown> = Promise.resolve();
  let backgroundCooldown: Promise<void> | undefined;
  let sequence = 0;
  let globalGeneration = 0;

  function publish(answers: Answers, rescan = false) {
    if (answers !== snapshot.answers) {
      try {
        const entries = [...answers]
          .slice(-STORAGE_LIMIT)
          .map(([key, answer]) => [
            key,
            { at: answer.at, quants: [...answer.quants] },
          ]);
        storage.setItem(
          STORAGE_KEY,
          JSON.stringify(Object.fromEntries(entries)),
        );
      } catch {
        // Storage blocked.
      }
    }
    snapshot = { answers, scanVersion: snapshot.scanVersion + Number(rescan) };
    for (const listener of listeners) {
      listener();
    }
  }

  function generation(repoId: string): number {
    return generations.get(repoKey(repoId)) ?? globalGeneration;
  }

  function fresh(repoId: string): boolean {
    const answer = snapshot.answers.get(repoKey(repoId));
    return answer !== undefined && now() - answer.at < RECHECK_MS;
  }

  function canScan(repoId: string): boolean {
    const key = repoKey(repoId);
    return !inFlight.has(key) && !failed.has(key) && !fresh(repoId);
  }

  /** partial: root weights are unchecked, so their verdict and the answer's age stand. */
  function record(
    repoId: string,
    variants: readonly VariantUpdate[],
    requestedAt: number,
    partial = false,
  ) {
    if (requestedAt !== generation(repoId)) {
      return;
    }
    const quants = new Set(
      variants
        .filter((variant) => variant.downloaded && variant.update_available)
        .map((variant) => variant.quant.toLowerCase()),
    );
    const key = repoKey(repoId);
    const prior = snapshot.answers.get(key);
    if (partial && prior?.quants.has(WHOLE_CHECKPOINT)) {
      quants.add(WHOLE_CHECKPOINT);
    }
    if (!partial) {
      failed.delete(key);
    }
    const answers = new Map(snapshot.answers);
    answers.delete(key);
    answers.set(key, { quants, at: partial ? (prior?.at ?? 0) : now() });
    publish(answers);
  }

  function readSerial<T>(
    read: () => Promise<T> | undefined,
    background = false,
  ): Promise<T | undefined> {
    let retryAfter: Promise<void> | undefined;
    const next = readTail.then(async () => {
      if (background && backgroundCooldown) {
        retryAfter = backgroundCooldown;
        return;
      }
      const pending = read();
      if (!background || !pending) {
        return pending;
      }
      try {
        return await pending;
      } finally {
        backgroundCooldown = new Promise<void>((resolve) =>
          setTimeout(resolve, BACKGROUND_SCAN_GAP_MS),
        ).then(() => {
          backgroundCooldown = undefined;
        });
      }
    });
    readTail = next.catch(() => undefined);
    return next.then((result) =>
      retryAfter ? retryAfter.then(() => readSerial(read, true)) : result,
    );
  }

  return {
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getSnapshot: () => snapshot,
    generation,
    fresh,
    canScan,
    record,
    readSerial,
    beginScan(repoId: string) {
      if (!canScan(repoId)) {
        return undefined;
      }
      const key = repoKey(repoId);
      inFlight.add(key);
      const requestedAt = generation(repoId);
      return (variants?: readonly VariantUpdate[], partial = false) => {
        inFlight.delete(key);
        if (requestedAt !== generation(repoId)) {
          publish(snapshot.answers, true);
        } else if (variants) {
          record(repoId, variants, requestedAt, partial);
          if (partial) {
            failed.add(key); // The root check failed: no retry this session.
          }
        } else {
          failed.add(key);
        }
      };
    },
    forget(repoId: string, quant: string) {
      const key = repoKey(repoId);
      generations.set(key, ++sequence);
      failed.delete(key);
      const answer = snapshot.answers.get(key);
      if (answer?.quants.has(quant.toLowerCase())) {
        const quants = new Set(answer.quants);
        quants.delete(quant.toLowerCase());
        const answers = new Map(snapshot.answers);
        answers.delete(key);
        answers.set(key, { ...answer, quants });
        publish(answers);
      }
    },
    invalidate(repoId?: string) {
      if (!repoId) {
        globalGeneration = ++sequence;
        generations.clear();
        failed.clear();
        publish(new Map(), true);
        return;
      }
      const key = repoKey(repoId);
      generations.set(key, ++sequence);
      failed.delete(key);
      const answers = new Map(snapshot.answers);
      answers.delete(key);
      publish(answers, true);
    },
  };
}
