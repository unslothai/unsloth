// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Player from "../src/features/library/audio-playback.ts";
import { jsxRuntime } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const names = await import("../src/features/library/file-name.ts");

const settle = () => new Promise((resolve) => setTimeout(resolve));

function player(refuse?: string, page: object[] = []) {
  const errors: unknown[] = [];
  const heard: string[] = [];
  let onPlay: (event: object) => void = () => undefined;
  class FakeAudio extends EventTarget {
    readyState = 4;
    src = "";
    paused = true;
    currentTime = 0;
    duration = 60;
    onplay?: () => void;
    onpause?: () => void;
    onloadedmetadata?: () => void;
    async play() {
      heard.push(this.src);
      if (refuse) throw Object.assign(new Error("refused"), { name: refuse });
      this.paused = false;
      this.onplay?.();
    }
    pause() {
      if (this.paused) return;
      this.paused = true;
      this.onpause?.();
    }
    removeAttribute() {}
  }
  let made: FakeAudio | undefined;
  Object.assign(globalThis, {
    Audio: class extends FakeAudio {
      constructor() {
        super();
        made = this;
      }
    },
    document: {
      querySelectorAll: () => page,
      addEventListener: (_type: string, listener: typeof onPlay) => {
        onPlay = listener;
      },
    },
  });
  const module = loadWithStubs<typeof Player>(
    new URL("../src/features/library/audio-playback.ts", import.meta.url),
    {
      "@/i18n": { translate: (key: string) => key },
      "@/lib/toast": { toast: { error: (title: unknown) => errors.push(title) } },
      "@/lib/object-url-cache": {
        acquireObjectUrl: (key: string) => ({
          url: Promise.resolve(`blob:${key}`),
          release: () => undefined,
        }),
      },
      react: { useSyncExternalStore: (_subscribe: unknown, read: () => unknown) => read() },
      "./api": {
        errorMessage: String,
        fetchLibraryStreamUrl: async ({ id }: { id: string }) => `stream:${id}`,
      },
      "./file-name": names,
      "./song-parts": {},
    },
  );
  return {
    ...module,
    errors,
    heard,
    ready: () => made?.onloadedmetadata?.(),
    played: (target: object) => onPlay({ target }),
  };
}

const clip = (id: string) =>
  ({ id, name: id, updatedAt: 1, sizeBytes: 1, contentType: "audio/wav" }) as never;

test("a recording sent in a chat plays from its file, the rest from a link", async () => {
  const { libraryTrack } = player();
  assert.equal(await libraryTrack(clip("upload:a")).url(), "stream:upload:a");
  assert.match(await libraryTrack(clip("attachment:m:1")).url(), /^blob:sound:attachment:m:1/);
});

test("a second press while a clip loads does not bring back the one before", async () => {
  const p = player();
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  p.ready();
  let link = (_url: string) => undefined as void;
  const loading = p.playTrack({
    id: "b",
    name: "b",
    url: () => new Promise((resolve) => (link = resolve)),
  });
  p.seekTo(7);
  p.resumePlayback();
  assert.deepEqual(p.heard, ["stream:audio:a"]);
  link("b");
  await loading;
  assert.deepEqual(p.heard, ["stream:audio:a", "b"]);
});

test("a row hears only of its own clip", async () => {
  const p = player();
  assert.equal(p.usePlaybackOf("audio:a"), "off");
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  p.ready();
  assert.equal(p.usePlaybackOf("audio:a"), "playing");
  assert.equal(p.usePlaybackOf("audio:b"), "off");
  p.pausePlayback();
  p.seekTo(7);
  assert.equal(p.usePlaybackOf("audio:a"), "loaded");
  assert.equal(p.usePlaybackOf("audio:b"), "off");
});

test("the wave of a paused clip follows a seek made in another player", async () => {
  const p = player();
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  p.ready();
  p.pausePlayback();
  const played = { style: { width: "" } };
  let leave: () => void = () => undefined;
  const { Wave } = loadWithStubs<{ Wave: (props: object) => unknown }>(
    new URL("../src/features/audio/simple/wave.tsx", import.meta.url),
    {
      react: {
        useEffect: (run: () => typeof leave, deps?: unknown[]) => {
          const stop = run();
          if (!deps) leave = stop;
        },
        useMemo: (make: () => unknown) => make(),
        useRef: (first: unknown) => ({ current: first === null ? played : first }),
        useState: (first: unknown) => [first, () => undefined],
      },
      "react/jsx-runtime": jsxRuntime,
      "@/features/library/audio-playback": p,
      "@/lib/utils": { cn: () => "" },
      "../components/waveform-peaks": { formatSeconds: String },
      "./use-box-size": { useBoxSize: () => [null, { width: 200 }] },
    },
  );
  Object.assign(globalThis, { cancelAnimationFrame: () => undefined });
  Wave({ sound: null, length: 60, loaded: true, playing: false, height: 20, name: "a" });
  assert.equal(played.style.width, "0%");
  p.seekTo(30);
  assert.equal(played.style.width, "50%");
  leave();
  p.seekTo(45);
  assert.equal(played.style.width, "50%");
});

test("only a sound that can be heard pauses the player", async () => {
  const p = player();
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  p.ready();
  p.played({ muted: true });
  assert.equal(p.getPlayback().playing, true);
  p.played({ muted: false });
  assert.equal(p.getPlayback().playing, false);
});

test("a voice elsewhere pauses the player, and playing again stops it once", async () => {
  const p = player();
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  p.ready();
  let stops = 0;
  const ended = p.soundStarted(() => {
    stops += 1;
  });
  assert.equal(p.getPlayback().playing, false);
  assert.equal(p.getPlayback().track?.id, "audio:a");
  p.resumePlayback();
  assert.equal(stops, 1);
  ended();
  p.pausePlayback();
  p.resumePlayback();
  assert.equal(stops, 1);
});

test("a browser that wants a press first leaves the clip ready, with no error", async () => {
  const p = player("NotAllowedError");
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  await settle();
  assert.deepEqual(p.errors, []);
  assert.equal(p.getPlayback().track?.id, "audio:a");
  assert.equal(p.getPlayback().playing, false);
});

test("deleting the playing clip, or a part of a split song, stops it", async () => {
  const p = player();
  const part = { id: "audio:drums", url: async () => "drums" };
  await p.playTrack({ ...p.libraryTrack(clip("audio:voice")), id: "split:1", layers: [part] });
  p.stopLibraryAudioOf(["audio:other"]);
  assert.equal(p.getPlayback().track?.id, "split:1");
  p.stopLibraryAudioOf(["audio:drums"]);
  assert.equal(p.getPlayback().track, null);
});
