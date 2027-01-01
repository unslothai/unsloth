// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

import { getAuthSessionEpoch } from "@/features/auth";
import { guardedLocalStorage } from "@/features/characters/guarded-storage";
import { settleEach } from "@/lib/settle-each";
import { type AudioGalleryClip, audioFileAlive, deleteAudioClip, fetchAudioBlob, runAudio } from "../api";
import { sourceFileUrl } from "../audio-run-request";
import { type JoinLine, joinClips } from "../records/sound-tools-api";
import type { VoiceCard } from "../records/voice-cards";
import { greetNewClip } from "../records/when-ready";
import { type StoryKind, type StoryLine, type StoryPart, digest, lineKey } from "./story-lines";
import { OWN_VOICE } from "./story-voices";
import type { Saying } from "./story-words";

export interface StoryJob {
  text: string;
  kind: StoryKind;
  parts: StoryPart[];
  model: string | null;
  voiceOption: string | null;
  sayings: readonly Saying[];
}
export type StoryPhase = "idle" | "making" | "joining" | "stopped" | "trouble" | "done";

interface StoryRun {
  phase: StoryPhase;
  job: StoryJob | null;
  now: { part: number; line: StoryLine } | null;
  ready: number;
  total: number;
  failed: Record<string, string>;
  error: string | null;
  spent: number;
  since: number | null;
  measured: { letters: number; ms: number; lines: number };
  clips: { id: string; title: string; seconds: number; part: number }[];
  joined: number[];
  made: Record<string, string>;
  saved: Record<string, { id: string; seconds: number }>;
  desk: StoryDesk | null;
}

export const useStoryRun = create<StoryRun>()(
  persist(
    (): StoryRun => ({
      phase: "idle",
      job: null,
      now: null,
      ready: 0,
      total: 0,
      failed: {},
      error: null,
      spent: 0,
      since: null,
      measured: { letters: 0, ms: 0, lines: 0 },
      clips: [],
      joined: [],
      made: {},
      saved: {},
      desk: null,
    }),
    { name: "unsloth_audio_story_parts", version: 1, partialize: ({ made, saved }) => ({ made, saved }) },
  ),
);
const { getState: get, setState: set } = useStoryRun;

const GIVE_UP = 3;
const MOST_TITLE = 300;
const message = (error: unknown) => (error instanceof Error && error.message ? error.message : "The model sent no sound.");

let turn = 0;
let working: Promise<void> = Promise.resolve();
let givesWay = false;
let loaded: string | null = null;
export function storyModelIs(model: string | null) {
  loaded = model;
}
const inFlight = new Map<string, Promise<string>>();
let ours = new Set<string>();
let hard = new Set<string>();
let greet: ((clipId: string) => void) | null = null;
export function onStoryMade(listener: ((clipId: string) => void) | null) {
  greet = listener;
}

export const onStoryStopped = (listener: (run: StoryRun) => void) =>
  useStoryRun.subscribe((now, was) => {
    if (now.phase !== was.phase && (now.phase === "stopped" || now.phase === "trouble")) listener(now);
  });

async function speak(voice: VoiceCard, text: string, voiceOption: string | null) {
  const response = await runAudio(
    voice.saved
      ? {
          workflow: "clone",
          text,
          inputs: { reference: { voice_id: voice.saved.id }, reference_text: voice.saved.transcript },
          options: {},
          part: true,
        }
      : {
          workflow: "speak",
          text,
          options: voiceOption && voice.option ? { [voiceOption]: voice.option } : {},
          part: true,
        },
  );
  const clip = response.clips[0];
  if (!clip) throw new Error("The model sent no sound.");
  return clip;
}

const keyOf = (line: StoryLine, job: StoryJob) => lineKey(line, job.model, job.sayings);
const chapterKey = ({ title, lines }: StoryPart, job: StoryJob) =>
  digest([title, ...lines.map((line, l) => `${keyOf(line, job)} ${l === lines.length - 1 ? "" : line.gap}`)].join("\u0000"));

function make(line: StoryLine, job: StoryJob): Promise<string> {
  const key = keyOf(line, job);
  const busy = inFlight.get(key);
  if (busy) return busy;
  const started = Date.now();
  const mine = ours;
  const next = speak(line.voice, line.spoken, job.voiceOption)
    .then(({ id }) => {
      const { made, measured } = get();
      mine.add(key);
      set({
        made: { ...made, [key]: id },
        measured: {
          letters: measured.letters + line.spoken.length,
          ms: measured.ms + Date.now() - started,
          lines: measured.lines + 1,
        },
      });
      if (get().job === job) set({ ready: countReady(job) });
      return id;
    })
    .finally(() => inFlight.delete(key));
  inFlight.set(key, next);
  return next;
}

const pauseClock = () => {
  const { spent, since } = get();
  return { spent: spent + (since === null ? 0 : Date.now() - since), since: null };
};

const countReady = (job: StoryJob) => {
  const { made, joined } = get();
  return job.parts.reduce(
    (sum, part, i) => sum + (joined.includes(i) ? part.lines.length : part.lines.filter((line) => made[keyOf(line, job)]).length),
    0,
  );
};

async function join(part: StoryPart, at: number, job: StoryJob, mine: number, skip: ReadonlySet<string>): Promise<boolean> {
  const lines = part.lines.filter(({ id }) => !skip.has(id));
  if (lines.length === 0) {
    set(({ joined }) => ({ joined: [...joined, at] }));
    return true;
  }
  for (let again = 0; ; again += 1) {
    const { made } = get();
    try {
      const clip = await joinClips({
        kind: job.kind,
        title: part.title.slice(0, MOST_TITLE),
        prompt: part.prompt,
        lines: lines.map((line) => ({
          clip_id: made[keyOf(line, job)],
          text: line.text,
          speaker: line.speaker,
          voice: line.voice.name,
          voice_id: job.kind === "long" ? undefined : line.voice.id,
          gap_s: line.gap,
        })),
      });
      const gone = new Set(lines.map((line) => keyOf(line, job)));
      set((state) => ({
        made: Object.fromEntries(Object.entries(state.made).filter(([key]) => !gone.has(key))),
        joined: [...state.joined, at],
        clips: [...state.clips, { id: clip.id, title: part.title, seconds: clip.duration_s, part: at }],
        ...(skip.size === 0 && { saved: { ...state.saved, [chapterKey(part, job)]: { id: clip.id, seconds: clip.duration_s } } }),
      }));
      if (greet) greet(clip.id);
      else void greetNewClip(clip.id, () => false);
      return true;
    } catch (error) {
      const lost = /line (\d+) is no longer/i.exec(message(error));
      const line = lost && again < lines.length ? lines[Number(lost[1]) - 1] : undefined;
      if (!line || mine !== turn) throw error;
      const lostKey = keyOf(line, job);
      set(({ made: had }) => ({ made: Object.fromEntries(Object.entries(had).filter(([key]) => key !== lostKey)) }));
      await make(line, job);
    }
  }
}

async function dropDeletedChapters(mine: number) {
  const checked = await Promise.all(
    get().clips.map(async (clip) => ({ clip, alive: await audioFileAlive(sourceFileUrl({ kind: "clip", id: clip.id })) })),
  );
  const gone = new Map(checked.filter(({ alive }) => !alive).map(({ clip }) => [clip.id, clip.part]));
  if (gone.size === 0 || mine !== turn) return;
  const parts = new Set(gone.values());
  set(({ joined, clips, saved }) => ({
    joined: joined.filter((at) => !parts.has(at)),
    clips: clips.filter(({ id }) => !gone.has(id)),
    saved: Object.fromEntries(Object.entries(saved).filter(([, { id }]) => !gone.has(id))),
  }));
}

async function work(job: StoryJob, mine: number, without: boolean) {
  if (get().clips.length > 0) await dropDeletedChapters(mine);
  if (mine !== turn) return;
  set({ ready: countReady(job) });
  let streak = 0;
  for (const [at, part] of job.parts.entries()) {
    if (get().joined.includes(at)) continue;
    for (const line of part.lines) {
      if (mine !== turn) return;
      if (get().made[keyOf(line, job)] || get().failed[line.id]) continue;
      set({ now: { part: at, line } });
      let problem: unknown = null;
      for (let go = 0; go < 2; go += 1) {
        if (givesWay || (loaded !== null && loaded !== job.model)) {
          set({ phase: "stopped", now: null, error: "Another model was loaded.", ready: countReady(job), ...pauseClock() });
          return;
        }
        try {
          await make(line, job);
          problem = null;
          break;
        } catch (error) {
          problem = error;
          if (mine !== turn) return;
          // Refused: another model is loaded, and the page may name it before a retry.
          if ((error as { status?: number }).status === 409) {
            set({ phase: "stopped", now: null, error: message(error), ready: countReady(job), ...pauseClock() });
            return;
          }
        }
      }
      if (mine !== turn) return;
      if (problem === null) {
        streak = 0;
        continue;
      }
      if (!hard.has(keyOf(line, job))) streak += 1;
      set(({ failed }) => ({ failed: { ...failed, [line.id]: message(problem) } }));
      if (streak >= GIVE_UP) {
        for (const { lines } of job.parts) for (const one of lines) if (get().failed[one.id]) hard.add(keyOf(one, job));
        set({ phase: "stopped", now: null, error: message(problem), failed: {}, ...pauseClock() });
        return;
      }
    }
    if (mine !== turn) return;
    const bad = new Set(part.lines.map(({ id }) => id).filter((id) => get().failed[id]));
    if (bad.size > 0 && !without) continue;
    set({ phase: "joining", now: null });
    try {
      await join(part, at, job, mine, bad);
    } catch (error) {
      if (mine === turn) set({ phase: "stopped", now: null, error: message(error), ...pauseClock() });
      return;
    }
    if (mine !== turn) return;
    set({ phase: "making", ready: countReady(job) });
  }
  const left = get().joined.length < job.parts.length;
  set({ phase: left ? "trouble" : "done", now: null, ...pauseClock() });
  if (!left) forgetParts();
}

function forgetParts() {
  const { made } = get();
  const parts = Object.entries(made);
  set({ made: Object.fromEntries(parts.filter(([key]) => !ours.has(key))), saved: {} });
  const mine = parts.filter(([key]) => ours.has(key));
  const epoch = getAuthSessionEpoch();
  // Another account may have signed in while a part waited.
  void settleEach(mine, async ([, id]) => {
    if (getAuthSessionEpoch() === epoch) await deleteAudioClip(id);
  });
  ours = new Set();
}

function go(job: StoryJob, without = false) {
  const mine = ++turn;
  set({ phase: "making", error: null, now: null, since: Date.now() });
  set({ ready: countReady(job), total: job.parts.reduce((sum, { lines }) => sum + lines.length, 0) });
  working = work(job, mine, without);
}

export async function pauseTheStory() {
  const { phase } = get();
  if (phase !== "making" && phase !== "joining") return;
  givesWay = true;
  try {
    await working;
  } finally {
    givesWay = false;
  }
}

function keptOf(was: StoryJob, job: StoryJob): Pick<StoryRun, "joined" | "clips"> {
  const { joined, clips } = get();
  const left = [...joined];
  const moved = new Map<number, number>();
  job.parts.forEach(({ title, lines }, to) => {
    const at = left.findIndex((from) => {
      const old = was.parts[from];
      return (
        old.title === title &&
        old.lines.length === lines.length &&
        old.lines.every(
          (line, l) =>
            keyOf(line, was) === keyOf(lines[l], job) &&
            (l === lines.length - 1 || line.gap === lines[l].gap),
        )
      );
    });
    if (at >= 0) moved.set(left.splice(at, 1)[0], to);
  });
  return {
    joined: [...moved.values()],
    clips: clips.flatMap((clip) => {
      const part = moved.get(clip.part);
      return part === undefined ? [] : [{ ...clip, part }];
    }),
  };
}

function keptFromBefore(job: StoryJob): Pick<StoryRun, "joined" | "clips"> {
  const left = { ...get().saved };
  const clips = job.parts.flatMap((part, at) => {
    const key = chapterKey(part, job);
    const clip = left[key];
    delete left[key];
    return clip ? [{ ...clip, title: part.title, part: at }] : [];
  });
  return { joined: clips.map(({ part }) => part), clips };
}

export function readTheStory(job: StoryJob) {
  const { phase, job: was } = get();
  if (phase === "making" || phase === "joining") return;
  if (was !== null && phase !== "done" && phase !== "idle") set(keptOf(was, job));
  else set({ ...keptFromBefore(job), spent: 0 });
  if (was?.text !== job.text) {
    ours = new Set();
    hard = new Set();
  }
  if (was?.model !== job.model) set({ measured: { letters: 0, ms: 0, lines: 0 } });
  set({ job, failed: {}, desk: null });
  go(job);
}

export function stopTheStory() {
  const { phase, job } = get();
  if (phase !== "making" || !job) return;
  turn += 1;
  set({ phase: "stopped", now: null, ready: countReady(job), ...pauseClock() });
}

export function tryAgain(job: StoryJob, lineId?: string) {
  const { job: was, failed, phase } = get();
  if (!was || phase !== "trouble") return;
  const keys = (of: StoryJob) => new Map(of.parts.flatMap(({ lines }) => lines.map((line) => [line.id, keyOf(line, of)])));
  const [before, now] = [keys(was), keys(job)];
  const waits = ([id]: [string, string]) => lineId !== undefined && id !== lineId && before.get(id) === now.get(id);
  set({ ...keptOf(was, job), job, failed: Object.fromEntries(Object.entries(failed).filter(waits)) });
  go(job);
}

export function finishWithout() {
  const { job, phase } = get();
  if (job && phase === "trouble") go(job, true);
}

export function startOver() {
  turn += 1;
  const { job } = get();
  if (job) for (const { lines } of job.parts) for (const line of lines) ours.add(keyOf(line, job));
  set({
    phase: "idle",
    job: null,
    now: null,
    failed: {},
    error: null,
    ready: 0,
    total: 0,
    spent: 0,
    since: null,
    joined: [],
    clips: [],
    desk: null,
  });
  hard = new Set();
  forgetParts();
}

export function timeLeft({ job, measured, made, joined }: Pick<StoryRun, "job" | "measured" | "made" | "joined">): number | null {
  if (!job || measured.lines < 3 || measured.letters === 0) return null;
  let letters = 0;
  job.parts.forEach((part, i) => {
    if (!joined.includes(i)) for (const line of part.lines) if (!made[keyOf(line, job)]) letters += line.spoken.length;
  });
  return (letters * measured.ms) / measured.letters;
}

const heard = new Map<string, Promise<string>>();
export const hearKey = (voice: VoiceCard, text: string, model: string | null, sayings: readonly Saying[]) =>
  lineKey({ voice, spoken: text }, model, sayings);

export function hearLine(voice: VoiceCard, text: string, key: string, voiceOption: string | null): Promise<string> {
  const had = heard.get(key);
  if (had) return had;
  const next = speak(voice, text, voiceOption).then(async (clip) => {
    const blob = await fetchAudioBlob(clip.url).finally(() => void deleteAudioClip(clip.id).catch(() => undefined));
    return URL.createObjectURL(blob);
  });
  heard.set(key, next);
  next.catch(() => heard.delete(key));
  return next;
}

interface StoryDesk {
  text: string;
  choices: Record<string, string>;
  picks: Record<string, string>;
  skipped: readonly string[];
  added: readonly string[];
  voices: Record<string, string>;
  episode: { model: string | null; lines: readonly object[]; swaps: Record<string, string> } | null;
}
const ENOUGH = 20_000;

export const useStoryDesk = create<StoryDesk>()(
  persist((): StoryDesk => ({ text: "", choices: {}, picks: {}, skipped: [], added: [], voices: {}, episode: null }), {
    name: "unsloth_audio_story_desk",
    version: 1,
    storage: createJSONStorage(() => guardedLocalStorage),
    partialize: (desk) => ({ ...desk, text: desk.text.slice(0, ENOUGH) }),
  }),
);

export function keepVoices(voices: ReadonlyMap<string, VoiceCard>) {
  const had = useStoryDesk.getState().voices;
  const now = [...voices].flatMap(([id, voice]) => {
    const kept = voice.id === OWN_VOICE.id ? had[id] : voice.id;
    return kept ? [[id, kept] as const] : [];
  });
  if (now.length !== Object.keys(had).length || now.some(([id, voice]) => had[id] !== voice))
    useStoryDesk.setState({ voices: Object.fromEntries(now) });
}

function phrasesOf(text: string): Set<string> {
  const words = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return new Set(words.map((_, i) => words.slice(i, i + 3).join(" ")));
}

function sameStory(before: string, now: string): boolean {
  const most = Math.min(before.length, now.length);
  let same = 0;
  while (same < most && before[same] === now[same]) same += 1;
  let end = 0;
  while (end < most - same && before[before.length - 1 - end] === now[now.length - 1 - end]) end += 1;
  if ((same + end) * 4 >= Math.max(before.length, now.length)) return true;
  const [had, has] = [phrasesOf(before), phrasesOf(now)];
  return [...has].filter((phrase) => had.has(phrase)).length * 4 >= Math.min(had.size, has.size);
}

export function deskFor(text: string) {
  const { text: before, added } = useStoryDesk.getState();
  if (!text.trim() || text === before) return;
  if (sameStory(before, text)) useStoryDesk.setState({ text });
  else {
    if (get().job?.text === before) set({ desk: useStoryDesk.getState() });
    const here = new Set(text.split("\n").map((line) => line.split(/[:：]/, 1)[0].trim().toLowerCase()));
    useStoryDesk.setState({ text, choices: {}, skipped: [], voices: {}, episode: null, added: added.filter((name) => here.has(name.toLowerCase())) });
  }
}

export function openEpisode(text: string, clip: Pick<AudioGalleryClip, "model" | "settings"> | null) {
  deskFor(text);
  if (!clip) return useStoryDesk.setState({ episode: null });
  const all = Array.isArray(clip.settings?.lines) ? (clip.settings.lines as JoinLine[]) : [];
  const lines = new Map(
    all.map(({ speaker, voice, voice_id }) => [JSON.stringify([speaker, voice, voice_id]), { speaker, voice, voice_id }]),
  );
  useStoryDesk.setState({ episode: { model: clip.model, lines: [...lines.values()], swaps: {} }, voices: {} });
}

export function backToStory(): string | null {
  const { job, desk } = get();
  if (!job) return null;
  if (desk) useStoryDesk.setState({ ...desk, text: job.text });
  set({ desk: null });
  return job.text;
}
