// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";
import { type VoiceGender, genderIn } from "../records/voice-gender";
import { GenderPick } from "../simple/gender-pick";
import { DIALOG, LINK, SOFT, STRONG } from "../simple/look";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import { Field } from "./field";
import { LanguageSelect } from "./language-select";

export interface VoiceDetails {
  name: string;
  transcript: string;
  language: string;
  description?: string;
  gender?: VoiceGender | null;
}

export function SaveVoiceDialog({
  open,
  onOpenChange,
  mode,
  initial,
  voiceId,
  onSubmit,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  mode: "create" | "edit";
  initial: VoiceDetails;
  voiceId?: string;
  onSubmit: (details: VoiceDetails) => Promise<void>;
}) {
  const typed = useRef(false);
  const shown = useRef<HTMLDivElement>(null);
  const keep = (event: Event) => {
    if (typed.current) event.preventDefault();
  };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        ref={shown}
        onOpenAutoFocus={() => {
          typed.current = false;
        }}
        onInput={() => {
          typed.current = true;
        }}
        onInteractOutside={keep}
        onEscapeKeyDown={keep}
        className={cn(DIALOG, "sm:max-w-md")}
      >
        {/* Content unmounts on close, so each open starts from its own values. */}
        <SaveVoiceForm
          mode={mode}
          initial={initial}
          voiceId={voiceId}
          onCancel={() => onOpenChange(false)}
          onSubmit={async (details) => {
            const saved = shown.current;
            await onSubmit(details);
            // Closed while saving and opened again: that one is not done.
            if (shown.current === saved) onOpenChange(false);
          }}
        />
      </DialogContent>
    </Dialog>
  );
}

export function SaveVoiceForm({
  mode,
  initial,
  voiceId,
  bare = false,
  onCancel,
  onSubmit,
}: {
  mode: "create" | "edit";
  initial: VoiceDetails;
  voiceId?: string;
  bare?: boolean;
  onCancel: () => void;
  onSubmit: (details: VoiceDetails) => Promise<void>;
}) {
  const [name, setName] = useState(initial.name.slice(0, 80));
  const [transcript, setTranscript] = useState(initial.transcript);
  const [language, setLanguage] = useState(initial.language);
  const [description, setDescription] = useState(initial.description ?? "");
  const [gender, setGender] = useState(
    initial.gender ?? genderIn(initial.description ?? ""),
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const clean = name.trim();
  // Voices are picked by name, so names must be unique; the list may not be loaded yet.
  useEffect(() => {
    const voices = useAudioVoicesStore.getState();
    if (!voices.loaded) void voices.refresh();
  }, []);
  const taken = useAudioVoicesStore((state) =>
    state.voices.some(
      (voice) =>
        voice.id !== voiceId &&
        voice.name.trim().toLowerCase() === clean.toLowerCase(),
    ),
  );

  const submit = async () => {
    if (!clean || taken || saving) return;
    setSaving(true);
    setError(null);
    try {
      await onSubmit({
        name: clean,
        transcript: transcript.trim(),
        language,
        description: description.trim(),
        gender,
      });
    } catch (reason) {
      setError(
        reason instanceof Error ? reason.message : "Could not save the voice.",
      );
      setSaving(false);
    }
  };

  return (
    <form
      className="grid gap-5"
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
    >
      {!bare && (
        <DialogHeader>
          <DialogTitle className="text-ui-21">
            {mode === "create" ? "Keep this voice" : "Edit voice"}
          </DialogTitle>
          <DialogDescription>
            {mode === "create"
              ? "Give it a name and it can say anything, any time."
              : "Change its name, how it sounds and what its recording says."}
          </DialogDescription>
        </DialogHeader>
      )}
      <Field label="Name" htmlFor="save-voice-name">
        <Input
          id="save-voice-name"
          value={name}
          maxLength={80}
          // biome-ignore lint/a11y/noAutofocus: the dialog opens to name the voice.
          autoFocus={true}
          onFocus={(event) => event.currentTarget.select()}
          onChange={(event) => setName(event.target.value)}
          placeholder="Narrator"
        />
      </Field>
      <Field label="The voice is" htmlFor="save-voice-gender">
        <div id="save-voice-gender">
          <GenderPick value={gender} onChange={setGender} />
        </div>
      </Field>
      <Field label="How it sounds" htmlFor="save-voice-description">
        <Input
          id="save-voice-description"
          value={description}
          maxLength={160}
          onChange={(event) => setDescription(event.target.value)}
          placeholder="Gruff and kind"
        />
      </Field>
      <details
        open={mode === "edit" || undefined}
        className="[&>*:nth-child(n+2)]:mt-5"
      >
        <summary className={cn(LINK, "w-max list-none text-ui-13 [&::-webkit-details-marker]:hidden")}>
          More about it
        </summary>
        <Field
          label="What's said in the clip"
          htmlFor="save-voice-transcript"
          hint="Optional. Saves transcribing the clip again next time."
        >
          <Textarea
            id="save-voice-transcript"
            value={transcript}
            maxLength={4000}
            onChange={(event) => setTranscript(event.target.value)}
            className="min-h-20"
          />
        </Field>
        <LanguageSelect
          id="save-voice-language"
          label="Language"
          value={language}
          onChange={setLanguage}
          emptyLabel="Not set"
        />
      </details>
      {mode === "create" && (
        <p className="text-ui-13 leading-snug text-muted-foreground">
          Only save a voice that is yours, or that you have permission to use.
        </p>
      )}
      {taken ? (
        <p className="text-ui-13 leading-snug text-muted-foreground [overflow-wrap:anywhere]">
          You already have a voice named {clean}. Pick another name.
        </p>
      ) : null}
      {error ? (
        <p role="alert" className="text-ui-13 leading-snug text-destructive [overflow-wrap:anywhere]">
          {error}
        </p>
      ) : null}
      <DialogFooter className="flex-wrap gap-2 sm:justify-end">
        <button type="button" onClick={onCancel} className={SOFT}>
          Cancel
        </button>
        <button
          type="submit"
          disabled={!clean || taken || saving}
          className={STRONG}
        >
          {saving ? "Keeping it…" : mode === "create" ? "Keep it" : "Save"}
        </button>
      </DialogFooter>
    </form>
  );
}
