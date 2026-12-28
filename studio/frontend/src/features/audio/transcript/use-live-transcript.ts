// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { transcribeAudioBlob } from "@/features/chat/adapters/studio-model-dictation-adapter";
import { encodeWav } from "@/features/chat/adapters/pcm-recorder";
import { stopLibraryAudio } from "@/features/library/audio-playback";
import { isTauri } from "@/lib/api-base";
import { useCallback, useEffect, useRef, useState } from "react";
import { uploadAudioInput } from "../api";
import type { AudioSourceSelection } from "../audio-run-request";
import { RECORDING_MAX_SECONDS } from "../audio-workspace-constants";
import type { AudioSttEngine } from "../catalog";
import { micErrorMessage } from "../hooks/audio-source-state";
import { type LiveCapture, openLiveCapture } from "./live-capture";
import {
  type LiveChunk,
  LiveCutter,
  type LiveRun,
  fallsBehind,
  joinLive,
} from "./live-chunks";

export type LivePhase = "off" | "opening" | "on" | "closing";

export interface LiveOptions {
  words: boolean;
  language: string;
  vocabulary: string;
  connection: { providerId: string; modelId: string } | null;
}

interface LiveSession {
  abort: AbortController;
  capture: LiveCapture | null;
  cutter: LiveCutter | null;
  queue: Promise<void>;
  runs: LiveRun[];
  text: string;
  live: boolean;
  limit: number;
  closing: boolean;
}

export interface UnsentRecording {
  name: string;
  blob: Blob;
  why: string;
}

const MESSAGE = {
  slow: "This model can't keep up live. Keep talking, the words come when you stop.",
  failed:
    "The words stopped coming, but you are still being recorded. They come when you stop.",
  unready: "The model did not load, but you are still being recorded.",
} as const;

const recordingName = () =>
  `Recording ${new Date().toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }).replace(/[/:\\]/g, ".")}.wav`;

export function useLiveTranscript({
  prepare,
  activeRef,
  onOver,
  onRecorded,
}: {
  prepare: () => Promise<{ model: string; engine: string } | null>;
  activeRef: { readonly current: boolean };
  onOver: () => void;
  onRecorded: (
    source: AudioSourceSelection | null,
    text: string,
    name: string,
  ) => void;
}) {
  const [phase, setPhase] = useState<LivePhase>("off");
  const [writing, setWriting] = useState(false);
  const [text, setText] = useState("");
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [unsent, setUnsent] = useState<readonly UnsentRecording[]>([]);
  const run = useRef<LiveSession | null>(null);
  const callbacks = useRef({ onOver, onRecorded });
  callbacks.current = { onOver, onRecorded };

  const end = useCallback((session: LiveSession) => {
    session.abort.abort();
    window.clearTimeout(session.limit);
    const blob = session.capture?.stop() ?? null;
    session.capture = null;
    return blob;
  }, []);

  const discard = useCallback(() => {
    const session = run.current;
    run.current = null;
    if (!session) return;
    end(session);
    setPhase("off");
    setText("");
    setNote(null);
    callbacks.current.onOver();
  }, [end]);

  const send = useCallback(
    async (blob: Blob, name: string): Promise<AudioSourceSelection | null> => {
      setPhase("closing");
      try {
        const record = await uploadAudioInput(blob, name);
        return {
          kind: "input",
          id: record.id,
          name,
          durationS: record.duration_s,
          expiresAt: record.expires_at,
          transcript: null,
          language: null,
        };
      } catch (reason) {
        const why = reason instanceof Error ? reason.message : "";
        setUnsent((list) => [...list, { name, blob, why }]);
        return null;
      }
    },
    [],
  );
  const letGo = useCallback(
    (item: UnsentRecording) =>
      setUnsent((list) => list.filter((other) => other !== item)),
    [],
  );
  const sendAgain = useCallback(
    async (item: UnsentRecording) => {
      if (run.current) return;
      setText("");
      letGo(item);
      const source = await send(item.blob, item.name);
      setPhase("off");
      if (source) callbacks.current.onRecorded(source, "", item.name);
    },
    [letGo, send],
  );

  const stop = useCallback(async () => {
    const session = run.current;
    if (!session || session.closing) return;
    const blob = session.capture && end(session);
    if (!blob) return discard();
    session.closing = true;
    const name = recordingName();
    const source = await send(blob, name);
    if (run.current !== session) return;
    run.current = null;
    setPhase("off");
    callbacks.current.onRecorded(source, session.text, name);
  }, [discard, end, send]);

  const start = useCallback(
    async ({ words, language, vocabulary, connection }: LiveOptions) => {
      if (run.current) return;
      stopLibraryAudio();
      const abort = new AbortController();
      const session: LiveSession = {
        abort,
        capture: null,
        cutter: null,
        queue: Promise.resolve(),
        runs: [],
        text: "",
        live: words,
        limit: 0,
        closing: false,
      };
      run.current = session;
      setPhase("opening");
      setWriting(words);
      setText("");
      setNote(null);
      setError(null);
      const mine = () => run.current === session;
      const giveUp = (why: string) => {
        session.live = false;
        if (mine()) setNote(why);
      };

      const target =
        connection || !words
          ? Promise.resolve({ model: connection?.modelId ?? "", engine: "" })
          : prepare().catch(() => null);

      const write = (chunk: LiveChunk | null) => {
        if (!chunk?.speech || !session.live) return;
        const rate = session.capture?.rate ?? 16_000;
        session.queue = session.queue.then(async () => {
          const model = await target;
          if (!(model && session.live) || abort.signal.aborted) return;
          const began = performance.now();
          try {
            const said = await transcribeAudioBlob(
              new Blob([encodeWav(chunk.samples, rate)], { type: "audio/wav" }),
              {
                model: model.model,
                engine: connection
                  ? undefined
                  : (model.engine as AudioSttEngine),
                providerId: connection?.providerId,
                language,
                vocabulary: vocabulary ? [vocabulary] : undefined,
                signal: abort.signal,
              },
            );
            if (abort.signal.aborted) return;
            session.text = joinLive(session.text, said);
            if (mine()) setText(session.text);
            session.runs.push({
              seconds: chunk.seconds,
              took: (performance.now() - began) / 1000,
            });
            if (fallsBehind(session.runs)) giveUp(MESSAGE.slow);
          } catch {
            if (!abort.signal.aborted) giveUp(MESSAGE.failed);
          }
        });
      };

      try {
        const capture = await openLiveCapture({
          wanted: () => mine() && activeRef.current,
          onSamples: (samples) => write(session.cutter?.push(samples) ?? null),
          onLost: () => void stop(),
        });
        if (!capture) {
          if (mine()) discard();
          return;
        }
        session.capture = capture;
        session.cutter = new LiveCutter(capture.rate);
      } catch (reason) {
        if (!mine()) return;
        discard();
        setError(micErrorMessage(reason, isTauri));
        return;
      }
      session.limit = window.setTimeout(
        () => void stop(),
        // A tab in the background fires late, and a connection refuses anything longer.
        (RECORDING_MAX_SECONDS - 5) * 1000,
      );
      setStartedAt(Date.now());
      setPhase("on");
      if (!(await target) && !session.closing) giveUp(MESSAGE.unready);
    },
    [prepare, activeRef, discard, stop],
  );

  useEffect(() => {
    if (!activeRef.current && run.current) void stop();
  });
  const losable = phase !== "off" || unsent.length > 0;
  useEffect(() => {
    if (!losable) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [losable]);
  useEffect(
    () => () => {
      const session = run.current;
      run.current = null;
      if (session) end(session);
    },
    [end],
  );

  const level = useCallback(() => run.current?.capture?.level() ?? 0, []);
  const clearError = useCallback(() => setError(null), []);
  return {
    phase,
    writing,
    text,
    startedAt,
    note,
    error,
    clearError,
    level,
    start,
    stop,
    discard,
    unsent,
    sendAgain,
    letGo,
  };
}

export type LiveTranscript = ReturnType<typeof useLiveTranscript>;
