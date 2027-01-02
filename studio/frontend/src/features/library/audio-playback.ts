// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { useSyncExternalStore } from "react";
import { acquireObjectUrl } from "@/lib/object-url-cache";
import { type LibraryItem, errorMessage, fetchLibraryBlob, fetchLibraryStreamUrl } from "./api";
import { embeddedBlobType, itemVersion, streamsPreview } from "./file-name";
import { joinParts, levelsFor } from "./song-parts";

export interface Track {
  id: string;
  name: string;
  url: () => Promise<string>;
  item?: LibraryItem;
  seconds?: number | null;
  layers?: readonly { id: string; url: () => Promise<string> }[];
  first?: string;
}

export interface Playback {
  track: Track | null;
  playing: boolean;
  ended: boolean;
  dismissed: boolean;
  duration: number | null;
  rate: number;
  quiet: ReadonlySet<string>;
  levels: Readonly<Record<string, number>>;
}

export const SPEEDS = [0.75, 1, 1.25, 1.5, 2] as const;
export const SKIP_S = 10;

const NONE: ReadonlySet<string> = new Set();
const LOST_S = 0.3;
const READY_WITHIN_MS = 4000;
let player: HTMLAudioElement | null = null;
let single: HTMLAudioElement | null = null;
let mixer: { context: AudioContext; audio: HTMLAudioElement; source: AudioNode } | null = null;
let gains: ReadonlyMap<string, GainNode> = new Map();
let song: { key: string; url: string } | null = null;
let joining: AbortController | null = null;
let gathering: symbol | null = null;
let layers: { id: string; audio: HTMLAudioElement }[] = [];
let state: Playback = {
  track: null,
  playing: false,
  ended: false,
  dismissed: false,
  duration: null,
  rate: 1,
  quiet: NONE,
  levels: {},
};
// A late link must not start an abandoned clip.
let generation = 0;
let startAt: number | null = null;
let held = false;
const listeners = new Set<() => void>();

function set(next: Partial<Playback>): void {
  state = { ...state, ...next };
  for (const listener of listeners) listener();
}

let releaseFile: (() => void) | null = null;
function wholeFile(item: LibraryItem): Promise<string> {
  releaseFile?.();
  const file = acquireObjectUrl(`sound:${itemVersion(item)}`, () =>
    fetchLibraryBlob(item, embeddedBlobType("audio", item.contentType)),
  );
  releaseFile = file.release;
  return file.url;
}

export const libraryTrack = (item: LibraryItem): Track => ({
  id: item.id,
  name: item.name,
  url: () =>
    streamsPreview(item.id, "audio") ? fetchLibraryStreamUrl(item) : wholeFile(item),
  item,
  seconds: item.audio?.durationS ?? item.media?.durationS ?? null,
});

const finite = (value: number | undefined): number | null =>
  value !== undefined && Number.isFinite(value) ? value : null;

export function playbackSeconds(): number {
  return startAt ?? player?.currentTime ?? 0;
}

function dropLayers(): void {
  for (const { audio } of layers) {
    audio.pause();
    audio.removeAttribute("src");
  }
  layers = [];
  gathering = null;
  joining?.abort();
  restMixer();
}

const restMixer = (): void => void mixer?.context.suspend().catch(() => undefined);

/** Must run during the press, or the browser keeps it silent. */
function wakeMixer(): void {
  try {
    if (!mixer) {
      const context = new AudioContext();
      const audio = new Audio();
      mixer = { context, audio, source: context.createMediaElementSource(audio) };
      audio.load();
    }
    void mixer.context.resume().catch(() => undefined);
  } catch {
    mixer = null;
  }
}

async function joined(ids: readonly string[], urls: readonly string[]): Promise<string | null> {
  if (!mixer) return null;
  const { context, source } = mixer;
  const work = new AbortController();
  joining = work;
  const late = setTimeout(() => work.abort(), READY_WITHIN_MS);
  try {
    const key = ids.join();
    if (song?.key !== key) {
      const sound = await joinParts(urls, (data) => context.decodeAudioData(data), work.signal);
      if (song) URL.revokeObjectURL(song.url);
      song = { key, url: URL.createObjectURL(sound) };
    }
    await Promise.race([
      context.resume(),
      new Promise((_, stop) => work.signal.addEventListener("abort", stop, { once: true })),
    ]);
    gains = levelsFor(source, ids);
    return song.url;
  } catch {
    return null;
  } finally {
    clearTimeout(late);
  }
}

export function stopLibraryAudio(): void {
  generation += 1;
  startAt = null;
  held = false;
  player?.pause();
  dropLayers();
  if (song) URL.revokeObjectURL(song.url);
  song = null;
  if (state.track === null) return;
  announce(null);
  set({ track: null, playing: false, ended: false, duration: null, quiet: NONE, levels: {} });
}

export function stopLibraryAudioUnlessShown(shown: ReadonlySet<string>): void {
  if (state.track !== null && !shown.has(state.track.id)) stopLibraryAudio();
}

export function stopLibraryAudioOf(ids: readonly string[]): void {
  const { track } = state;
  if (ids.some((id) => id === track?.id || id === track?.item?.id || track?.layers?.some((part) => part.id === id)))
    stopLibraryAudio();
}

function failed(track: Track, error: unknown, mine: number): void {
  if (mine !== generation) return;
  // play() rejection and error event may both fire.
  generation += 1;
  startAt = null;
  dropLayers();
  announce(null);
  set({ track: null, playing: false, ended: false, duration: null });
  toast.error(translate("library.audio.playFailed", { name: track.name }), {
    description: errorMessage(error),
  });
}

const elsewhere = new Set<() => void>();

export function soundStarted(stop?: () => void): () => void {
  if (state.playing) pausePlayback();
  announce(null);
  if (stop) elsewhere.add(stop);
  return () => {
    if (stop) elsewhere.delete(stop);
  };
}

function quietOthers(): void {
  for (const stop of [...elsewhere]) stop();
  if (typeof document === "undefined") return;
  for (const other of document.querySelectorAll<HTMLMediaElement>("audio, video"))
    if (!other.muted) other.pause();
}

async function load(
  track: Track,
  from: number,
  keep: boolean,
  again = keep,
): Promise<void> {
  const mine = ++generation;
  held = false;
  player?.pause();
  dropLayers();
  const parts = track.layers ?? [];
  if (parts.length > 0) wakeMixer();
  startAt = from;
  set({
    track,
    playing: true,
    ended: false,
    duration: track.seconds ?? (keep ? state.duration : null),
    quiet: keep ? state.quiet : NONE,
    levels: keep ? state.levels : {},
  });
  let url: string;
  let others: string[];
  let whole: string | null = null;
  try {
    [url, ...others] = await Promise.all([
      track.url(),
      ...parts.map((layer) => layer.url()),
    ]);
    if (mine === generation && parts.length > 0)
      whole = await joined([track.first ?? "", ...parts.map(({ id }) => id)], [url, ...others]);
  } catch (error) {
    failed(track, error, mine);
    return;
  }
  if (mine !== generation) return;
  single ??= new Audio();
  const audio = whole && mixer ? mixer.audio : single;
  player = audio;
  audio.onloadedmetadata = () => {
    if (mine !== generation) return;
    if (startAt) audio.currentTime = startAt;
    startAt = null;
    audio.playbackRate = state.rate;
    set({ duration: finite(audio.duration) ?? state.duration });
  };
  audio.onplay = () => mine === generation && set({ playing: true, ended: false });
  audio.onpause = () => {
    if (mine !== generation || gathering) return;
    for (const layer of layers) layer.audio.pause();
    if (audio.paused) restMixer();
    set({ playing: false });
  };
  audio.onended = () => {
    if (mine !== generation) return;
    startAt = null;
    set({ playing: false, ended: true, dismissed: false });
  };
  audio.onerror = () => {
    const reached = audio.currentTime;
    if (mine === generation && reached > 0 && !again) void load(track, reached, true);
    else failed(track, audio.error?.message ?? "", mine);
  };
  audio.src = whole ?? url;
  layers = (whole ? [] : parts).map(({ id }, i) => {
    const layer = new Audio(others[i]);
    layer.preload = "auto";
    return { id, audio: layer };
  });
  audio.ontimeupdate = layers.length > 0 ? keepTogether : null;
  applyQuiet();
  start(track, mine);
}

function keepTogether(): void {
  if (gathering) return;
  const at = player?.currentTime ?? 0;
  for (const { audio } of layers) {
    if (audio.ended) continue;
    if (Math.abs(audio.currentTime - at) > LOST_S) audio.currentTime = at;
    if (state.playing && audio.paused) void audio.play().catch(() => undefined);
  }
}

function ready(audio: HTMLAudioElement): Promise<void> {
  return new Promise((go) => {
    const waits = new AbortController();
    const done = () => {
      clearTimeout(late);
      waits.abort();
      go();
    };
    const late = setTimeout(done, READY_WITHIN_MS);
    const look = () => {
      if (audio.error || audio.ended || (audio.readyState >= 3 && !audio.seeking)) done();
    };
    for (const event of ["canplay", "seeked", "error"])
      audio.addEventListener(event, look, { signal: waits.signal });
    look();
  });
}

async function gather(mine: number): Promise<boolean> {
  const here = Symbol();
  gathering = here;
  const all = [player as HTMLAudioElement, ...layers.map(({ audio }) => audio)];
  for (const audio of all) audio.pause();
  set({ playing: true, ended: false });
  const allReady = () => Promise.all(all.map(ready));
  const current = () => gathering === here && mine === generation;
  await allReady();
  if (!current()) return false;
  const at = playbackSeconds();
  for (const audio of all) {
    audio.playbackRate = state.rate;
    if (audio.currentTime !== at) audio.currentTime = at;
  }
  await allReady();
  if (!current()) return false;
  gathering = null;
  if (player?.ended) set({ playing: false, ended: true, dismissed: false });
  return state.playing;
}

function applyQuiet(): void {
  if (!player) return;
  const { track, quiet, levels } = state;
  if (player === mixer?.audio) {
    for (const [id, gain] of gains) gain.gain.value = quiet.has(id) ? 0 : (levels[id] ?? 1);
    return;
  }
  player.muted = Boolean(track?.first && quiet.has(track.first));
  player.volume = levels[track?.first ?? ""] ?? 1;
  for (const { id, audio } of layers) {
    audio.muted = quiet.has(id);
    audio.volume = levels[id] ?? 1;
  }
}

export function setLevel(id: string, level: number): void {
  set({ levels: { ...state.levels, [id]: Math.min(1, Math.max(0, level)) } });
  applyQuiet();
}

export function setQuiet(quiet: ReadonlySet<string>): void {
  set({ quiet });
  applyQuiet();
}

function start(track: Track, mine: number): void {
  quietOthers();
  announce(track);
  if (player === mixer?.audio) wakeMixer();
  if (layers.length > 0) void gather(mine).then((met) => met && begin(track, mine));
  else begin(track, mine);
}

function begin(track: Track, mine: number): void {
  for (const { audio } of layers) void audio.play().catch(() => undefined);
  player?.play().catch((error: unknown) => {
    const refused = error instanceof Error ? error.name : "";
    if (refused === "AbortError") return;
    // Safari needs a press first.
    if (refused === "NotAllowedError") return void (mine === generation && set({ playing: false }));
    failed(track, error, mine);
  });
}

function announce(track: Track | null): void {
  if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return;
  if (typeof MediaMetadata === "undefined") return;
  const session = navigator.mediaSession;
  session.metadata = track && new MediaMetadata({ title: track.name, artist: "Unsloth" });
  session.setActionHandler("play", track && resumePlayback);
  session.setActionHandler("pause", track && pausePlayback);
  session.setActionHandler("seekbackward", track && (() => skipBy(-SKIP_S)));
  session.setActionHandler("seekforward", track && (() => skipBy(SKIP_S)));
}

export function playTrack(track: Track, from = 0): Promise<void> {
  if (state.track?.id === track.id && player && startAt === null) {
    player.currentTime = from;
    set({ ended: false });
    if (player.paused || layers.length > 0) start(track, generation);
    return Promise.resolve();
  }
  return load(track, from, false);
}

export function pausePlayback(): void {
  if (startAt !== null && state.playing) {
    generation += 1;
    held = true;
    dropLayers();
  }
  player?.pause();
  if (state.playing) set({ playing: false });
}

export function resumePlayback(): void {
  if (!state.track || state.playing) return;
  if (held) return void load(state.track, startAt ?? 0, true, false);
  if (!player) return;
  if (state.ended) player.currentTime = 0;
  start(state.track, generation);
}

export async function toggleTrack(track: Track): Promise<void> {
  if (state.track?.id !== track.id) return load(track, 0, false);
  if (state.playing) pausePlayback();
  else resumePlayback();
}

export function seekTo(seconds: number): void {
  if (!state.track) return;
  const at = Math.min(Math.max(0, seconds), state.duration ?? seconds);
  if (startAt !== null) startAt = at;
  else if (player) {
    player.currentTime = at;
    if (layers.length > 0 && state.playing) start(state.track, generation);
  }
  set({ ended: false });
}

export const skipBy = (seconds: number): void => seekTo(playbackSeconds() + seconds);

export function setPlaybackRate(rate: number): void {
  if (player) player.playbackRate = rate;
  for (const { audio } of layers) audio.playbackRate = rate;
  set({ rate });
}

export function dismissEnded(): void {
  if (state.ended) set({ dismissed: true });
}

export function onPlaybackChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

const current = () => state;
export const getPlayback = current;

export const usePlayback = (): Playback =>
  useSyncExternalStore(onPlaybackChange, current, current);

/** For lists: a row that is not the one playing sleeps through play, pause, seek and volume. */
export function usePlaybackOf(id: string): "off" | "loaded" | "playing" {
  const read = () => {
    if (state.track?.id !== id || state.ended) return "off";
    return state.playing ? "playing" : "loaded";
  };
  return useSyncExternalStore(onPlaybackChange, read, read);
}

if (typeof document !== "undefined")
  // Capture: media events do not bubble.
  document.addEventListener(
    "play",
    ({ target }) => {
      if (!(target as HTMLMediaElement).muted) soundStarted();
    },
    true,
  );
