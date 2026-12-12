// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { useLocale, useT } from "@/i18n";
import { detectTranslateLanguage } from "./detect-language";
import { interpreterLanguage, resolveInterpreterDirection } from "./interpreter-language";
import {
  findTranslateLanguage,
  TRANSLATE_LANGUAGES,
  translateLanguageLabel,
  translateSpeechTag,
  translateTranscriptionTag,
} from "./languages";
import { CHAT_TRANSLATE_MODEL } from "./models";
import { runTranslation, TranslateRunError } from "./translate-runner";
import { useInterpreterVoice } from "./use-interpreter-voice";

type Turn = { id: number; from: string; target: string; text: string; output: string };

function LanguageSelect({
  label, emptyLabel, value, onChange, options, disabled,
}: {
  label: string;
  emptyLabel: string;
  value: string;
  onChange: (value: string) => void;
  options: readonly { code: string; label: string }[];
  disabled: boolean;
}) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      {label}
      <select
        className="h-9 rounded-md border bg-background px-2 text-sm"
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
      >
        <option value="">{emptyLabel}</option>
        {options.map((option) => (
          <option key={option.code} value={option.code}>{option.label}</option>
        ))}
      </select>
    </label>
  );
}

export function InterpreterPage({ onExit }: { onExit: () => void }) {
  const locale = useLocale();
  const t = useT();
  const [languageOverride, setLanguageOverride] = useState("");
  const [otherLanguage, setOtherLanguage] = useState("");
  const [turnLanguage, setTurnLanguage] = useState("");
  const [draft, setDraft] = useState("");
  const [readTurn, setReadTurn] = useState(false);
  const [handsFree, setHandsFree] = useState(false);
  const [resumeListening, setResumeListening] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [partial, setPartial] = useState<Turn | null>(null);
  const [error, setError] = useState("");
  const runRef = useRef<AbortController | null>(null);
  const nextId = useRef(0);
  const defaultLanguage = languageOverride || interpreterLanguage(locale) || "";
  const options = useMemo(
    () => TRANSLATE_LANGUAGES.map((language) => ({
      code: language.code,
      label: translateLanguageLabel(language, locale),
    })).sort((a, b) => a.label.localeCompare(b.label, locale)),
    [locale],
  );

  useEffect(() => () => runRef.current?.abort(), []);

  async function interpret(text: string, speak: boolean, listenAgain = false) {
    if (runRef.current || !text.trim() || !defaultLanguage) return;
    setDraft(text);
    setError("");

    const detected = turnLanguage || detectTranslateLanguage(text);
    const direction = resolveInterpreterDirection(defaultLanguage, detected, otherLanguage);
    if (!direction) {
      setHandsFree(false);
      setError(t(interpreterLanguage(detected ?? "")
        ? "translate.interpreter.chooseOther"
        : "translate.interpreter.unknownLanguage"));
      return;
    }
    const from = findTranslateLanguage(direction.from);
    const target = findTranslateLanguage(direction.target);
    if (!from || !target) return;

    const run = new AbortController();
    runRef.current = run;
    const turn = { id: nextId.current++, from: from.code, target: target.code, text, output: "" };
    setPartial(turn);

    try {
      const { output } = await runTranslation({
        text,
        modelId: CHAT_TRANSLATE_MODEL,
        custom: null,
        prompt: {
          sourceCode: from.code,
          sourceName: from.name,
          targetName: target.name,
          mode: "semantic",
          tone: "default",
        },
        signal: run.signal,
        onPhase: () => {},
        onOutput: (output) => {
          if (!run.signal.aborted) setPartial({ ...turn, output });
        },
      });
      run.signal.throwIfAborted();
      setTurns((previous) => [...previous, { ...turn, output }]);
      setOtherLanguage(direction.otherLanguage);
      setTurnLanguage("");
      setDraft("");
      setReadTurn(false);
      if (speak) voice.speak(output, translateSpeechTag(target.code));
      if (listenAgain) setResumeListening(true);
    } catch (cause) {
      if (!run.signal.aborted) {
        setHandsFree(false);
        setError(t(cause instanceof TranslateRunError
          ? `translate.errors.${cause.code}`
          : "translate.interpreter.failed"));
      }
    } finally {
      if (runRef.current === run && !run.signal.aborted) {
        runRef.current = null;
        setPartial(null);
      }
    }
  }

  const voice = useInterpreterVoice({
    language: turnLanguage ? translateTranscriptionTag(turnLanguage) : undefined,
    onTranscript: (text, listenAgain) => {
      setReadTurn(true);
      void interpret(text, true, listenAgain);
    },
    onCaptureEnded: (transcript) => {
      if (transcript === null) setHandsFree(false);
    },
  });
  const busy = partial !== null || voice.dictating || voice.finalizing;
  const editingLocked = handsFree || busy;
  const chooseMicLanguage = !voice.microphoneDetectsLanguage && !turnLanguage;
  const languageName = (code: string) =>
    options.find((option) => option.code === code)?.label ?? code;

  const startRecording = voice.start;
  useEffect(() => {
    if (!handsFree || !resumeListening || busy || voice.speaking) return;
    const timer = window.setTimeout(() => {
      setResumeListening(false);
      if (!startRecording({ handsFree: true })) setHandsFree(false);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [handsFree, resumeListening, busy, voice.speaking, startRecording]);

  function stop() {
    const run = runRef.current;
    runRef.current = null;
    run?.abort();
    setPartial(null);
    setHandsFree(false);
    setResumeListening(false);
    voice.stop();
  }

  function clear() {
    stop();
    setDraft("");
    setOtherLanguage("");
    setTurnLanguage("");
    setTurns([]);
    setReadTurn(false);
    setError("");
  }

  return (
    <main className="mx-auto flex w-full max-w-4xl flex-col gap-5 px-4 pb-10 pt-8 font-heading sm:px-8">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-ui-30 font-semibold">{t("translate.interpreter.title")}</h1>
        <Button type="button" variant="outline" onClick={onExit}>
          {t("translate.interpreter.back")}
        </Button>
      </header>
      <div className="grid gap-3 sm:grid-cols-2">
        <LanguageSelect
          label={t("translate.interpreter.defaultLanguage")}
          emptyLabel={t("translate.interpreter.chooseLanguage")}
          value={defaultLanguage}
          onChange={(value) => {
            setLanguageOverride(value);
            setError("");
          }}
          options={options}
          disabled={editingLocked}
        />
        <LanguageSelect
          label={t("translate.interpreter.otherLanguage")}
          emptyLabel={t("translate.interpreter.chooseLanguage")}
          value={otherLanguage === defaultLanguage ? "" : otherLanguage}
          onChange={(value) => {
            setOtherLanguage(value);
            setError("");
          }}
          options={options.filter(({ code }) => code !== defaultLanguage)}
          disabled={editingLocked}
        />
      </div>
      <form
        className="flex flex-col gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          if (!editingLocked) void interpret(draft, readTurn);
        }}
      >
        <textarea
          aria-label={t("translate.sourceLabel")}
          className="min-h-24 w-full resize-y rounded-md border bg-background p-3"
          placeholder={t("translate.interpreter.turnPlaceholder")}
          value={draft}
          disabled={editingLocked}
          dir="auto"
          onChange={(event) => {
            setDraft(event.target.value);
            setError("");
          }}
        />
        <div className="flex flex-wrap items-end gap-2">
          <LanguageSelect
            label={t("translate.interpreter.turnLanguage")}
            emptyLabel={t("translate.detectLanguage")}
            value={turnLanguage}
            onChange={(value) => {
              setTurnLanguage(value);
              setError("");
            }}
            options={options}
            disabled={editingLocked}
          />
          <Button type="submit" disabled={editingLocked || !defaultLanguage || !draft.trim()}>
            {t("translate.interpreter.translateTurn")}
          </Button>
          {voice.dictating && !voice.finalizing && !handsFree ? (
            <Button type="button" variant="outline" onClick={voice.finish}>
              {t("translate.interpreter.finishMic")}
            </Button>
          ) : !handsFree && (
            <Button
              type="button"
              variant="outline"
              disabled={busy || !defaultLanguage || Boolean(draft.trim()) || chooseMicLanguage}
              onClick={() => startRecording()}
            >
              {t("translate.interpreter.startMic")}
            </Button>
          )}
          {voice.microphoneDetectsLanguage && !handsFree && (
            <Button
              type="button"
              variant="outline"
              disabled={busy || !defaultLanguage || Boolean(draft.trim()) || Boolean(turnLanguage)}
              onClick={() => setHandsFree(startRecording({ handsFree: true }))}
            >
              {t("translate.interpreter.handsFree")}
            </Button>
          )}
          {(editingLocked || voice.speaking) && (
            <Button type="button" variant="ghost" onClick={stop}>{t("translate.stop")}</Button>
          )}
          {turns.length > 0 && (
            <Button type="button" variant="ghost" className="ms-auto" onClick={clear}>
              {t("translate.interpreter.clear")}
            </Button>
          )}
        </div>
        <p className="text-sm text-muted-foreground">{t("translate.interpreter.workingModel")}</p>
        {chooseMicLanguage && (
          <p className="text-sm text-muted-foreground">{t("translate.interpreter.chooseMicLanguage")}</p>
        )}
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        {voice.finalizing && (
          <p role="status" className="text-sm">{t("translate.interpreter.transcribing")}</p>
        )}
        {handsFree && voice.dictating && (
          <p role="status" className="text-sm">{t("translate.interpreter.listening")}</p>
        )}
      </form>
      <ol aria-label={t("translate.interpreter.title")} className="flex flex-col gap-3">
        {(partial ? [...turns, partial] : turns).map((turn) => (
          <li key={turn.id} className="rounded-lg border p-4">
            <p className="mb-1 text-sm font-medium">{languageName(turn.from)}</p>
            <p className="whitespace-pre-wrap break-words" dir="auto">{turn.text}</p>
            <p className="mb-1 mt-3 text-sm font-medium">{languageName(turn.target)}</p>
            <p className="whitespace-pre-wrap break-words" dir="auto">
              {turn.output || t("translate.interpreter.translating")}
            </p>
          </li>
        ))}
      </ol>
    </main>
  );
}
