// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { create } from "zustand";

import { AUTH_SESSION_CLEARED_EVENT, authFetch } from "@/features/auth";
import { toast } from "@/lib/toast";

export type ExampleMark = "starred" | "removed";
export type ExampleMarks = Readonly<Record<string, ExampleMark>>;

const ENDPOINT = "/api/settings/image-examples";

interface ExampleState {
  marks: ExampleMarks;
  loaded: boolean;
}

export const useExampleMarks = create<ExampleState>(() => ({
  marks: {},
  loaded: false,
}));

export const keptExamples = <T extends { id: string }>(
  examples: readonly T[],
  marks = useExampleMarks.getState().marks,
) => examples.filter(({ id }) => marks[id] !== "removed");

let session = 0;
let loading: Promise<void> | null = null;
// One request at a time, or an older answer could land last and win.
let queue: Promise<unknown> = Promise.resolve();
let waiting = 0;

async function ask(init?: RequestInit): Promise<ExampleMarks> {
  const asked = session;
  const response = await authFetch(ENDPOINT, init, {
    beforeRetry: () => {
      if (asked !== session) throw new Error("Signed out");
    },
  });
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  const { examples } = (await response.json()) as { examples?: ExampleMarks };
  if (!examples) throw new Error("No examples in the answer");
  return examples;
}

export function loadExampleMarks(): Promise<void> {
  const asked = session;
  loading ??= ask()
    .then((marks) => {
      if (asked === session && waiting === 0)
        useExampleMarks.setState({ marks });
    })
    .catch(() => {
      if (asked === session) loading = null;
    })
    .finally(
      () => asked === session && useExampleMarks.setState({ loaded: true }),
    );
  return loading;
}

const merged = (
  marks: ExampleMarks,
  changes: Record<string, ExampleMark | null>,
): ExampleMarks =>
  Object.fromEntries(
    Object.entries({ ...marks, ...changes }).filter(
      (entry): entry is [string, ExampleMark] => entry[1] !== null,
    ),
  );

export async function markExamples(
  changes: Record<string, ExampleMark | null>,
): Promise<boolean> {
  const asked = session;
  const before = useExampleMarks.getState().marks;
  useExampleMarks.setState({ marks: merged(before, changes) });
  waiting += 1;
  const run = queue.then(() =>
    asked === session
      ? ask({
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ examples: changes }),
        })
      : null,
  );
  queue = run.catch(() => undefined);
  try {
    const marks = await run;
    if (marks && asked === session && waiting === 1)
      useExampleMarks.setState({ marks });
    return true;
  } catch {
    if (asked !== session) return false;
    const now = useExampleMarks.getState().marks;
    const undone = Object.keys(changes)
      .filter((id) => (now[id] ?? null) === changes[id])
      .map((id) => [id, before[id] ?? null] as const);
    useExampleMarks.setState({
      marks: merged(now, Object.fromEntries(undone)),
    });
    toast.error("Could not save the change");
    return false;
  } finally {
    if (asked === session) waiting -= 1;
  }
}

export async function removeExamples(
  ids: readonly string[],
  noun: "image" | "clip" = "image",
) {
  if (ids.length === 0) return;
  const { marks } = useExampleMarks.getState();
  const before = Object.fromEntries(ids.map((id) => [id, marks[id] ?? null]));
  const gone = Object.fromEntries(ids.map((id) => [id, "removed" as const]));
  if (!(await markExamples(gone))) return;
  toast(
    ids.length === 1
      ? `${noun[0].toUpperCase()}${noun.slice(1)} deleted`
      : `${ids.length} ${noun}s deleted`,
    {
      action: { label: "Undo", onClick: () => void markExamples(before) },
    },
  );
}

export const removeExample = (id: string) => removeExamples([id]);

if (typeof window !== "undefined")
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    session += 1;
    waiting = 0;
    loading = null;
    useExampleMarks.setState({ marks: {}, loaded: false });
  });

export function useLoadedExampleMarks(wanted: boolean): ExampleState {
  const state = useExampleMarks();
  // biome-ignore lint/correctness/useExhaustiveDependencies: asks again after a sign-out, or once when it failed
  useEffect(() => {
    if (wanted) void loadExampleMarks();
  }, [wanted, state.loaded]);
  return state;
}
