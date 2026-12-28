// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { useSyncExternalStore } from "react";
import { acquireObjectUrl } from "@/lib/object-url-cache";
import { type LibraryItem, errorMessage, fetchLibraryBlob, fetchLibraryStreamUrl } from "./api";
import { embeddedBlobType, itemVersion, streamsPreview } from "./file-name";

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
  duration: number | null;
  rate: number;
  quiet: ReadonlySet<string>;
  levels: Readonly<Record<string, number>>;
}

export const SPEEDS = [0.75, 1, 1.25, 1.5, 2] as const;
export const SKIP_S = 10;

const NONE: ReadonlySet<string> = new Set();
const DRIFT_S = 0.06;
let player: HTMLAudioElement | null = null;
let layers: { id: string; audio: HTMLAudioElement }[] = [];
let state: Playback = {
  track: null,
  playing: false,
  ended: false,
  duration: null,
  rate: 1,
  quiet: NONE,
  levels: {},
};
// A late link must not start an abandoned clip.
let generation = 0;
let startAt: number | null = null;
const listeners = new Set<() => void>();

function set(next: Partial<Playback>): void {
  state = { ...state, ...next };
  for (const listener of listeners) listener();
}

let releaseFile: (() => void) | null = null;
/** A recording sent in a chat has no link to stream from. */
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
}

export function stopLibraryAudio(): void {
  generation += 1;
  startAt = null;
  player?.pause();
  dropLayers();
  if (state.track !== null)
    set({ track: null, playing: false, ended: false, duration: null, quiet: NONE, levels: {} });
}

export function stopLibraryAudioUnlessShown(shown: ReadonlySet<string>): void {
  if (state.track !== null && !shown.has(state.track.id)) stopLibraryAudio();
}

export function stopLibraryAudioOf(ids: readonly string[]): void {
  const { track } = state;
  if (ids.some((id) => id === track?.item?.id || track?.layers?.some((part) => part.id === id)))
    stopLibraryAudio();
}

function failed(track: Track, error: unknown, mine: number): void {
  if (mine !== generation) return;
  // play() rejection and error event may both fire.
  generation += 1;
  startAt = null;
  dropLayers();
  set({ track: null, playing: false, ended: false, duration: null });
  toast.error(translate("library.audio.playFailed", { name: track.name }), {
    description: errorMessage(error),
  });
}

function quietOthers(): void {
  if (typeof document === "undefined") return;
  for (const other of document.querySelectorAll("audio")) other.pause();
}

async function load(track: Track, from: number, again: boolean): Promise<void> {
  const mine = ++generation;
  player?.pause();
  dropLayers();
  startAt = from;
  set({
    track,
    playing: true,
    ended: false,
    duration: track.seconds ?? (again ? state.duration : null),
    quiet: again ? state.quiet : NONE,
    levels: again ? state.levels : {},
  });
  let url: string;
  let others: string[];
  try {
    [url, ...others] = await Promise.all([
      track.url(),
      ...(track.layers ?? []).map((layer) => layer.url()),
    ]);
  } catch (error) {
    failed(track, error, mine);
    return;
  }
  if (mine !== generation) return;
  player ??= new Audio();
  const audio = player;
  audio.onloadedmetadata = () => {
    if (mine !== generation) return;
    if (startAt) audio.currentTime = startAt;
    startAt = null;
    audio.playbackRate = state.rate;
    set({ duration: finite(audio.duration) ?? state.duration });
  };
  audio.onplay = () => mine === generation && set({ playing: true, ended: false });
  audio.onpause = () => {
    if (mine !== generation) return;
    for (const layer of layers) layer.audio.pause();
    set({ playing: false });
  };
  audio.onended = () => {
    if (mine !== generation) return;
    startAt = null;
    set({ playing: false, ended: true });
  };
  audio.onerror = () => {
    // A stream link expires; one that already played gets a new one, once.
    const reached = audio.currentTime;
    if (mine === generation && reached > 0 && !again) void load(track, reached, true);
    else failed(track, audio.error?.message ?? "", mine);
  };
  audio.src = url;
  layers = (track.layers ?? []).map(({ id }, i) => {
    const layer = new Audio(others[i]);
    layer.preload = "auto";
    return { id, audio: layer };
  });
  audio.ontimeupdate = layers.length > 0 ? keepTogether : null;
  applyQuiet();
  start(track, mine);
}

function keepTogether(): void {
  const at = player?.currentTime ?? 0;
  for (const { audio } of layers) {
    if (Math.abs(audio.currentTime - at) > DRIFT_S) audio.currentTime = at;
    if (audio.playbackRate !== state.rate) audio.playbackRate = state.rate;
    if (state.playing && audio.paused && !audio.ended) void audio.play().catch(() => undefined);
  }
}

function applyQuiet(): void {
  if (!player) return;
  const { track, quiet, levels } = state;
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
  player?.play().catch((error: unknown) => {
    const refused = error instanceof Error ? error.name : "";
    if (refused === "AbortError") return;
    // Safari wants a press before the first sound: leave it ready to be pressed.
    if (refused === "NotAllowedError") return void (mine === generation && set({ playing: false }));
    failed(track, error, mine);
  });
}

function announce(track: Track): void {
  if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return;
  if (typeof MediaMetadata === "undefined") return;
  navigator.mediaSession.metadata = new MediaMetadata({ title: track.name, artist: "Unsloth" });
  navigator.mediaSession.setActionHandler("play", resumePlayback);
  navigator.mediaSession.setActionHandler("pause", pausePlayback);
  navigator.mediaSession.setActionHandler("seekbackward", () => skipBy(-SKIP_S));
  navigator.mediaSession.setActionHandler("seekforward", () => skipBy(SKIP_S));
}

export function playTrack(track: Track, from = 0): Promise<void> {
  if (state.track?.id === track.id && player && startAt === null) {
    player.currentTime = from;
    set({ ended: false });
    if (player.paused) start(track, generation);
    return Promise.resolve();
  }
  return load(track, from, false);
}

export function pausePlayback(): void {
  if (startAt !== null) return stopLibraryAudio();
  player?.pause();
  if (state.playing) set({ playing: false });
}

export function resumePlayback(): void {
  // While it loads, the player still holds the clip before it.
  if (!(state.track && player) || state.playing) return;
  if (state.ended) player.currentTime = 0;
  start(state.track, generation);
}

export async function toggleTrack(track: Track): Promise<void> {
  if (state.track?.id !== track.id) return load(track, 0, false);
  if (state.playing) pausePlayback();
  else resumePlayback();
}

export const toggleLibraryAudio = (item: LibraryItem): Promise<void> =>
  toggleTrack(libraryTrack(item));

export function seekTo(seconds: number): void {
  if (!(player && state.track)) return;
  const at = Math.min(Math.max(0, seconds), state.duration ?? seconds);
  if (startAt === null) {
    player.currentTime = at;
    for (const { audio } of layers) audio.currentTime = at;
  } else startAt = at;
  set({ ended: false });
}

export const skipBy = (seconds: number): void => seekTo(playbackSeconds() + seconds);

export function setPlaybackRate(rate: number): void {
  if (player) player.playbackRate = rate;
  set({ rate });
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

const current = () => state;
export const getPlayback = current;

export const usePlayback = (): Playback =>
  useSyncExternalStore(subscribe, current, current);

export function useLibraryAudioPlaying(id: string): boolean {
  return useSyncExternalStore(
    subscribe,
    () => state.playing && state.track?.id === id,
  );
}

if (typeof document !== "undefined")
  // Capture: media events do not bubble, and the app's own player is not in the document.
  document.addEventListener(
    "play",
    ({ target }) =>
      state.playing && !(target as HTMLMediaElement).muted && pausePlayback(),
    true,
  );
