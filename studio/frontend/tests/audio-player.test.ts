// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Player from "../src/features/library/audio-playback.ts";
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
      react: {},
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

test("a clip pauses a video that can be heard, not a silent one", async () => {
  const paused: string[] = [];
  const video = (name: string, muted: boolean) => ({ muted, pause: () => paused.push(name) });
  const p = player(undefined, [video("film", false), video("tile", true)]);
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  assert.deepEqual(paused, ["film"]);
});

test("the media keys belong to the clip until it is closed or another sound begins", async () => {
  const keys: Record<string, unknown> = {};
  const session = {
    metadata: null as { title: string } | null,
    setActionHandler: (key: string, run: unknown) => {
      keys[key] = run;
    },
  };
  Object.defineProperty(globalThis, "navigator", { value: { mediaSession: session }, configurable: true });
  Object.assign(globalThis, {
    MediaMetadata: class {
      title: string;
      constructor({ title }: { title: string }) {
        this.title = title;
      }
    },
  });
  const held = () => [session.metadata?.title ?? null, Object.values(keys).filter(Boolean).length];
  const p = player();
  await p.playTrack(p.libraryTrack(clip("audio:a")));
  p.ready();
  assert.deepEqual(held(), ["audio:a", 4]);
  p.soundStarted();
  assert.deepEqual(held(), [null, 0]);
  p.resumePlayback();
  assert.deepEqual(held(), ["audio:a", 4]);
  p.stopLibraryAudio();
  assert.deepEqual(held(), [null, 0]);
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
