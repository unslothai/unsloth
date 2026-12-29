// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import * as readLimitedBlob from "../src/lib/read-limited-blob.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const MB = 1024 * 1024;
let probes = 0;
class FakeAudio {
  preload = "";
  duration = 7;
  onloadedmetadata: (() => void) | null = null;
  set src(_url: string) {
    probes += 1;
    queueMicrotask(() => this.onloadedmetadata?.());
  }
}
Object.assign(globalThis, { Audio: FakeAudio });
const { secondsOf } = await import(
  "../src/features/audio/components/waveform-decode.ts"
);

test("a WAV tells its length by its header, without a media element", async () => {
  const wav = (bytesPerSecond: number) => {
    const bytes = new Uint8Array(2 * MB);
    bytes.set(new TextEncoder().encode("RIFF____WAVEfmt "));
    new DataView(bytes.buffer).setUint32(28, bytesPerSecond, true);
    return new Blob([bytes]);
  };
  assert.equal(await secondsOf(wav(2_000)), (2 * MB) / 2_000);
  assert.equal(probes, 0);
  assert.equal(await secondsOf(new Blob([new Uint8Array(64)])), 7);
  assert.equal(probes, 1);
});

const calls: string[] = [];
let size = 0;
let status = 200;
let cancelled = 0;
let offline = false;
const authFetch = async (url: string, init?: RequestInit) => {
  const { Range: range } = (init?.headers ?? {}) as Record<string, string>;
  calls.push(range ? `${url} ${range} ${init?.cache}` : url);
  if (offline) throw new TypeError("Failed to fetch");
  if (status !== 200) return new Response("{}", { status });
  if (url.endsWith("/signed-url"))
    return Response.json({ url: "/link" });
  if (url.endsWith("?peaks=true")) return Response.json({ peaks: [1] });
  const body = new ReadableStream({
    pull(controller) {
      controller.enqueue(new Uint8Array(16));
      controller.close();
    },
    cancel() {
      cancelled += 1;
    },
  }, { highWaterMark: 0 });
  return new Response(body, { headers: { "content-length": String(size) } });
};
const requestStubs = {
  buildAudioRunBody: () => ({}),
  buildVoiceCreateBody: () => ({}),
  transcribeUrl: () => "/t",
  sourceFileUrl: ({ kind, id }: { kind: string; id: string }) => `/${kind}/${id}/file`,
};
const api = loadWithStubs<typeof import("../src/features/audio/api.ts")>(
  new URL("../src/features/audio/api.ts", import.meta.url),
  {
    "@/features/auth": { authFetch, getAuthToken: () => "t" },
    "@/lib/account-transition": { accountTransitionPending: () => false },
    "@/lib/api-base": { apiUrl: (path: string) => path },
    "@/lib/padded-reply": {},
    "@/lib/read-limited-blob": readLimitedBlob,
    "@/lib/format-fastapi-error": {
      formatApiErrorBody: () => null,
      readFastApiError: async () => "gone",
    },
    "./audio-run-request": requestStubs,
  },
);
test("a recording over the limit is not fetched, a smaller one is", async () => {
  size = 16;
  assert.equal((await api.fetchAudioBlobWithin("/f", 60 * MB))?.size, 16);
  size = 317 * MB;
  assert.equal(await api.fetchAudioBlobWithin("/f", 60 * MB), null);
  assert.equal(cancelled, 1, "the body is not fetched");
  cancelled = 0;
  calls.length = 0;
});

test("whether a recording is still there costs one byte, whatever its size", async () => {
  size = 317 * MB;
  assert.equal(await api.audioFileAlive("/clip/a/file"), true);
  assert.equal(await api.audioInputAlive("b"), true);
  assert.equal(cancelled, 2, "a server without ranges does not send the rest");
  status = 404;
  assert.equal(await api.audioFileAlive("/clip/a/file"), false);
  status = 500;
  assert.equal(await api.audioFileAlive("/clip/a/file"), true);
  status = 200;
  offline = true;
  assert.equal(await api.audioFileAlive("/clip/a/file"), true);
  offline = false;
  const asked = "/clip/a/file bytes=0-0 no-store";
  assert.deepEqual(calls.splice(0), [
    asked,
    "/input/b/file bytes=0-0 no-store",
    asked,
    asked,
    asked,
  ]);
});

test("playback redraws only the rows whose state changed", () => {
  const view = readSrc("features/audio/transcript/transcript-words.tsx");
  assert.match(view, /const TurnText = memo\(/);
  assert.doesNotMatch(view, /setPosition\(/);
  assert.match(view, /at=\{at < turn\.from \? -1 : Math\.min\(at, turn\.to\)\}/);
  const row = view.slice(view.indexOf("<TurnText"));
  assert.doesNotMatch(row.slice(0, row.indexOf("/>")), /=>|=\{\{|=\{\[/);
});
