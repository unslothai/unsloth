// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

// The page .tsx cannot be imported here, so its speech-to-text status is tested via its plain module.
import {
  type TranscriptionResidency,
  idleMonitorStatus,
  transcriptionRowStatus,
} from "../src/features/api-monitor/transcription-status.ts";
import {
  type LoadedModelEntry,
  describeSttStatus,
  withPendingLoads,
} from "../src/features/loaded-models/loaded-models-sources.ts";

const QWEN = "Qwen/Qwen3-ASR-1.7B";
const WHISPER = "openai/whisper-large-v3-turbo";

const READABLE: TranscriptionResidency = {
  checking: false,
  confirmingLoad: false,
};
const UNREADABLE: TranscriptionResidency = {
  checking: true,
  confirmingLoad: false,
};
const CONFIRMING: TranscriptionResidency = {
  checking: false,
  confirmingLoad: true,
};

/** The rows `useTranscriptionModels` hands the page: the last readable snapshot plus any pending load. */
function rows(resident: string | null, pending?: string): LoadedModelEntry[] {
  const polled = describeSttStatus({
    transformers: { loaded_model: resident },
  });
  return pending === undefined
    ? polled
    : withPendingLoads(polled, new Map([["stt", pending]]));
}

function monitor(
  entries: LoadedModelEntry[],
  residency: TranscriptionResidency,
) {
  const statuses = entries.map((entry) =>
    transcriptionRowStatus(entry, residency),
  );
  return {
    statuses,
    badge: idleMonitorStatus(0, statuses, residency.checking),
  };
}

test("a readable snapshot shows its resident rows as ready", () => {
  assert.deepEqual(monitor(rows(QWEN), READABLE), {
    statuses: ["ready"],
    badge: "ready",
  });
});

test("a load in progress shows its pending row as loading", () => {
  assert.deepEqual(monitor(rows(null, WHISPER), READABLE), {
    statuses: ["loading"],
    badge: "loading",
  });
});

test("an unreadable poll keeps cached rows without confirming them", () => {
  assert.deepEqual(monitor(rows(QWEN), UNREADABLE), {
    statuses: ["checking"],
    badge: "checking",
  });
});

test("a finished load of a model the cached snapshot already lists is checked, not ready", () => {
  // The cached row wins over the pending one, so nothing on it says a load just ran.
  const entries = rows(QWEN, QWEN);
  assert.equal(entries.length, 1);
  assert.notEqual(entries[0].loading, true);
  assert.deepEqual(monitor(entries, CONFIRMING), {
    statuses: ["checking"],
    badge: "checking",
  });
});

test("a finished load does not leave rows read before it ready", () => {
  // The new load may have evicted the older model, so the badge must not read Ready from it.
  const entries = rows(QWEN, WHISPER);
  assert.deepEqual(
    entries.map((entry) => entry.loading === true),
    [false, true],
  );
  assert.deepEqual(monitor(entries, CONFIRMING), {
    statuses: ["checking", "checking"],
    badge: "checking",
  });
});

test("a served chat model keeps the badge ready while speech-to-text is checked", () => {
  const statuses = rows(QWEN).map((entry) =>
    transcriptionRowStatus(entry, CONFIRMING),
  );
  assert.equal(idleMonitorStatus(1, statuses, false), "ready");
});

test("no rows reads as checking only while the read is failing", () => {
  assert.equal(idleMonitorStatus(0, [], true), "checking");
  assert.equal(idleMonitorStatus(0, [], false), "idle");
});
