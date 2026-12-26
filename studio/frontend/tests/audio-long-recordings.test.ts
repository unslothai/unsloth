// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { AudioPlaybackLinks } from "../src/features/audio/audio-playback-links.ts";
import * as waveformPeaks from "../src/features/audio/components/waveform-peaks.ts";
import * as readLimitedBlob from "../src/lib/read-limited-blob.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const { audioSourceReducer } = await import(
  "../src/features/audio/hooks/audio-source-state.ts"
);

const MB = 1024 * 1024;
let mediaSeconds: number | null = null;
let probes = 0;
let decodes = 0;
class FakeAudio {
  preload = "";
  duration = Number.NaN;
  onloadedmetadata: (() => void) | null = null;
  onerror: (() => void) | null = null;
  set src(_url: string) {
    probes += 1;
    this.duration = mediaSeconds ?? Number.POSITIVE_INFINITY;
    queueMicrotask(() => this.onloadedmetadata?.());
  }
}
class FakeOffline {
  async decodeAudioData() {
    decodes += 1;
    return {
      numberOfChannels: 1,
      duration: 2,
      getChannelData: () => new Float32Array([0.5, 1]),
    };
  }
}
Object.assign(globalThis, {
  Audio: FakeAudio,
  window: { OfflineAudioContext: FakeOffline },
});

const decode = loadWithStubs<
  typeof import("../src/features/audio/components/waveform-decode.ts")
>(new URL("../src/features/audio/components/waveform-decode.ts", import.meta.url), {
  "./waveform-peaks": waveformPeaks,
});
const blobOf = (bytes: number) => new Blob([new Uint8Array(bytes)]);

async function run(
  bytes: number | null,
  seconds: number | null,
  server?: () => Promise<number[]>,
) {
  mediaSeconds = seconds;
  probes = 0;
  decodes = 0;
  let asked = 0;
  const result = await decode.decodePeaks(
    bytes === null ? null : blobOf(bytes),
    server &&
      (() => {
        asked += 1;
        return server();
      }),
  );
  return { ...result, asked, probes, decodes };
}
const server = async () => [0.25, 1];

test("a short recording is decoded in the page and asks the server nothing", async () => {
  const small = await run(1000, 60, server);
  assert.deepEqual([small.asked, small.probes, small.decodes], [0, 0, 1]);
  assert.equal(small.peaks?.length, waveformPeaks.WAVEFORM_BARS);
  const larger = await run(2 * MB, 600, server);
  assert.deepEqual([larger.asked, larger.decodes], [0, 1]);
  assert.equal(larger.durationS, 2);
});

test("a long recording is never decoded in the page, however small its file", async () => {
  for (const [bytes, seconds] of [
    [2 * MB, 601],
    [2 * MB, 3 * 3600],
    // A browser recording names no length.
    [10 * MB, null],
    [61 * MB, 60],
  ] as const) {
    const long = await run(bytes, seconds, server);
    assert.deepEqual(
      [long.asked, long.decodes, long.peaks, long.durationS],
      [1, 0, [0.25, 1], seconds],
    );
  }
  const unfetched = await run(null, null, server);
  assert.deepEqual([unfetched.decodes, unfetched.peaks], [0, [0.25, 1]]);
});

test("a WAV tells its length by its header, without a media element", async () => {
  const wav = (bytesPerSecond: number) => {
    const bytes = new Uint8Array(2 * MB);
    bytes.set(new TextEncoder().encode("RIFF____WAVEfmt "));
    new DataView(bytes.buffer).setUint32(28, bytesPerSecond, true);
    return new Blob([bytes]);
  };
  for (const [bytesPerSecond, decoded] of [[192_000, 1], [2_000, 0]] as const) {
    probes = 0;
    decodes = 0;
    const { durationS } = await decode.decodePeaks(wav(bytesPerSecond), server);
    assert.deepEqual([probes, decodes], [0, decoded]);
    if (!decoded) assert.equal(durationS, (2 * MB) / 2_000);
  }
});

test("without bars from the server the player stays, with its flat placeholder", async () => {
  const failed = await run(2 * MB, 3600, () => Promise.reject(new Error("404")));
  assert.deepEqual([failed.peaks, failed.durationS, failed.decodes], [null, 3600, 0]);
  // No server copy to ask, such as a chat attachment: decoded as before.
  assert.equal((await run(2 * MB, 3600)).decodes, 1);
});

const calls: string[] = [];
let size = 0;
let status = 200;
let mints = 0;
let cancelled = 0;
const authFetch = async (url: string) => {
  calls.push(url);
  if (status !== 200) return new Response("{}", { status });
  if (url.endsWith("/signed-url"))
    return Response.json({ url: `/link?token=${++mints}` });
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
const sourceAudio = loadWithStubs<
  typeof import("../src/features/audio/source-audio.ts")
>(new URL("../src/features/audio/source-audio.ts", import.meta.url), {
  "./api": api,
  "./audio-run-request": requestStubs,
  "./components/waveform-decode": decode,
});

test("a recording over 60 MB plays from a signed link; a smaller one still takes one request", async () => {
  const links = new AudioPlaybackLinks();
  const { signal } = new AbortController();
  const source = { kind: "input", id: "a" } as const;
  size = 16;
  const short = await sourceAudio.openSourceAudio(source, links, signal);
  assert.match(short.url, /^blob:/);
  await short.decode();
  assert.deepEqual(calls.splice(0), ["/input/a/file"]);
  assert.equal(sourceAudio.renewSourceLink(source, links, short.url), null);

  size = 317 * MB;
  const long = await sourceAudio.openSourceAudio(source, links, signal);
  assert.equal(long.url, "/link?token=1");
  assert.equal(cancelled, 1, "the body is not fetched");
  assert.deepEqual((await long.decode()).peaks, [1]);
  assert.deepEqual(calls.splice(0), [
    "/input/a/file",
    "/input/a/signed-url",
    "/input/a/file?peaks=true",
  ]);
  assert.equal(
    await sourceAudio.renewSourceLink(source, links, long.url),
    "/link?token=2",
  );
  // A link that fails right after it was renewed is not an expired one.
  assert.equal(sourceAudio.renewSourceLink(source, links, "/link?token=2"), null);
});

test("a recording that is gone says so", async () => {
  status = 404;
  await assert.rejects(
    sourceAudio.openSourceAudio(
      { kind: "input", id: "a" },
      new AudioPlaybackLinks(),
      new AbortController().signal,
    ),
    (error: unknown) =>
      error instanceof api.AudioApiError && error.status === 404,
  );
});

test("a renewed link reaches only the recording it was signed for", () => {
  const state = {
    status: { phase: "ready" },
    preview: { key: "input:a", peaks: [1], durationS: 3, url: "/old" },
  } as const;
  const next = (key: string) =>
    audioSourceReducer(
      { ...state, preview: { ...state.preview, peaks: [1] } },
      { type: "link", key, url: "/new" },
    ).preview;
  assert.deepEqual(next("input:a"), { ...state.preview, url: "/new" });
  assert.equal(next("input:b").url, "/old");
});

test("playback redraws only the rows whose state changed", () => {
  const view = readSrc("features/audio/components/transcript-view.tsx");
  assert.match(view, /const SegmentRow = memo\(/);
  // The position changes four times a second; an hour has about 1,000 rows.
  assert.doesNotMatch(view, /setPosition\(/);
  const row = view.slice(view.indexOf("<SegmentRow"));
  // An inline function or object here would redraw every row each time.
  assert.doesNotMatch(row.slice(0, row.indexOf("/>")), /=>|=\{\{|=\{\[/);
});
