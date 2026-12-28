// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { deleteAudioClip, fetchAudioBlob, runAudio } from "../api";
import { joinClips } from "../records/sound-tools-api";
import type { VoiceCard } from "../records/voice-cards";
import { greetNewClip } from "../records/when-ready";
import { type StoryKind, type StoryLine, type StoryPart, lineKey } from "./story-lines";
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
    }),
    // Only ids: a reload picks the lines up again, and the text is not left on this computer.
    { name: "unsloth_audio_story_parts", version: 1, partialize: ({ made }) => ({ made }) },
  ),
);
const { getState: get, setState: set } = useStoryRun;

const GIVE_UP = 3;
const message = (error: unknown) => (error instanceof Error && error.message ? error.message : "The model sent no sound.");

let turn = 0;
let loaded: string | null = null;
/** The page says which model is loaded: another one stops the reading, or its voices would change half way. */
export function storyModelIs(model: string | null) {
  loaded = model;
}
const inFlight = new Map<string, Promise<string>>();
let greet: ((clipId: string) => void) | null = null;
export function onStoryMade(listener: ((clipId: string) => void) | null) {
  greet = listener;
}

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

/** Kept even when the run was stopped meanwhile, so going on does not make it twice. */
function make(line: StoryLine, job: StoryJob): Promise<string> {
  const key = keyOf(line, job);
  const busy = inFlight.get(key);
  if (busy) return busy;
  const started = Date.now();
  const next = speak(line.voice, line.spoken, job.voiceOption)
    .then(({ id }) => {
      const { made, measured } = get();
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
        title: part.title,
        prompt: part.prompt,
        lines: lines.map((line) => ({
          clip_id: made[keyOf(line, job)],
          text: line.text,
          speaker: line.speaker,
          voice: line.voice.name,
          gap_s: line.gap,
        })),
      });
      const gone = new Set(lines.map((line) => keyOf(line, job)));
      set((state) => ({
        made: Object.fromEntries(Object.entries(state.made).filter(([key]) => !gone.has(key))),
        joined: [...state.joined, at],
        clips: [...state.clips, { id: clip.id, title: part.title, seconds: clip.duration_s, part: at }],
      }));
      if (greet) greet(clip.id);
      else void greetNewClip(clip.id, () => false);
      return true;
    } catch (error) {
      // The server drops a part after a week; it is made again.
      const lost = /line (\d+) is no longer/i.exec(message(error));
      const line = lost && again < lines.length ? lines[Number(lost[1]) - 1] : undefined;
      if (!line || mine !== turn) throw error;
      const lostKey = keyOf(line, job);
      set(({ made: had }) => ({ made: Object.fromEntries(Object.entries(had).filter(([key]) => key !== lostKey)) }));
      await make(line, job);
    }
  }
}

async function work(job: StoryJob, mine: number, without: boolean) {
  let streak = 0;
  for (const [at, part] of job.parts.entries()) {
    if (get().joined.includes(at)) continue;
    for (const line of part.lines) {
      if (mine !== turn) return;
      if (get().made[keyOf(line, job)] || get().failed[line.id]) continue;
      set({ now: { part: at, line } });
      let problem: unknown = null;
      for (let go = 0; go < 2; go += 1) {
        if (loaded !== null && loaded !== job.model) {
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
        }
      }
      if (mine !== turn) return;
      if (problem === null) {
        streak = 0;
        continue;
      }
      streak += 1;
      set(({ failed }) => ({ failed: { ...failed, [line.id]: message(problem) } }));
      if (streak >= GIVE_UP) {
        // The model is gone, not the words: the lines are not to blame.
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
  set({ made: {} });
  for (const id of new Set(Object.values(made))) void deleteAudioClip(id).catch(() => undefined);
}

function go(job: StoryJob, without = false) {
  const mine = ++turn;
  set({ phase: "making", error: null, now: null, since: Date.now() });
  set({ ready: countReady(job), total: job.parts.reduce((sum, { lines }) => sum + lines.length, 0) });
  void work(job, mine, without);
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
        old.lines.every((line, l) => keyOf(line, was) === keyOf(lines[l], job))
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

export function readTheStory(job: StoryJob) {
  const { phase, job: was } = get();
  if (phase === "making" || phase === "joining") return;
  if (was !== null && phase !== "done" && phase !== "idle") set(keptOf(was, job));
  else set({ joined: [], clips: [], spent: 0 });
  if (was?.model !== job.model) set({ measured: { letters: 0, ms: 0, lines: 0 } });
  set({ job, failed: {} });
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
  });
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

export const useStoryDesk = create<{
  text: string;
  choices: Record<string, string>;
  picks: Record<string, string>;
  skipped: readonly string[];
  added: readonly string[];
}>()(() => ({ text: "", choices: {}, picks: {}, skipped: [], added: [] }));

function phrasesOf(text: string): Set<string> {
  const words = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return new Set(words.map((_, i) => words.slice(i, i + 3).join(" ")));
}

export function deskFor(text: string) {
  const { text: before, choices, skipped } = useStoryDesk.getState();
  if (!text.trim() || text === before) return;
  if (Object.keys(choices).length > 0 || skipped.length > 0) {
    const [had, now] = [phrasesOf(before), phrasesOf(text)];
    const shared = [...now].filter((phrase) => had.has(phrase)).length;
    if (shared * 4 < Math.min(had.size, now.size)) useStoryDesk.setState({ choices: {}, skipped: [] });
  }
  useStoryDesk.setState({ text });
}
