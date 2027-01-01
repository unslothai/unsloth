// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Delete02Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type FormEvent, useEffect, useRef, useState } from "react";
import {
  type Pronunciation,
  readPronunciations,
  savePronunciations,
} from "../records/sound-tools-api";
import { cn } from "@/lib/utils";
import { DIALOG, STRONG, SmallButton } from "../simple/look";
import { FieldLabel } from "./field";

const same = (a: string, b: string) =>
  a.toLocaleLowerCase() === b.toLocaleLowerCase();

export function PronunciationsDialog({
  open,
  onOpenChange,
}: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const [entries, setEntries] = useState<Pronunciation[] | null>(null);
  const [word, setWord] = useState("");
  const [say, setSay] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const wordField = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (!open) return;
    let live = true;
    setProblem(null);
    readPronunciations().then(
      (found) => live && setEntries(found),
      (error: Error) => live && setProblem(error.message),
    );
    return () => {
      live = false;
    };
  }, [open]);
  const save = async (next: Pronunciation[]) => {
    const before = entries;
    setEntries(next);
    setProblem(null);
    try {
      setEntries(await savePronunciations(next));
      return true;
    } catch (error) {
      setEntries(before);
      setProblem(
        error instanceof Error ? error.message : "Could not save the word",
      );
      return false;
    }
  };
  const add = async (event: FormEvent) => {
    event.preventDefault();
    const entry = { word: word.trim(), say: say.trim() };
    if (!entry.word || !entry.say || !entries) return;
    if (
      await save([
        entry,
        ...entries.filter((old) => !same(old.word, entry.word)),
      ])
    ) {
      setWord("");
      setSay("");
      wordField.current?.focus();
    }
  };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className={cn(DIALOG, "sm:max-w-md")}>
        <DialogHeader>
          <DialogTitle className="text-ui-21">
            Say words right
          </DialogTitle>
          <DialogDescription>
            Write a word the way it sounds. Every voice reads it that way from
            now on.
          </DialogDescription>
        </DialogHeader>
        <form
          onSubmit={(event) => void add(event)}
          className="flex items-end gap-2"
        >
          <FieldLabel
            className="grid min-w-0 flex-1 gap-1.5 text-ui-13 font-medium"
            htmlFor="say-word"
          >
            Word
            <Input
              ref={wordField}
              id="say-word"
              value={word}
              maxLength={80}
              placeholder="Nguyen"
              onChange={(event) => setWord(event.target.value)}
            />
          </FieldLabel>
          <FieldLabel
            className="grid min-w-0 flex-1 gap-1.5 text-ui-13 font-medium"
            htmlFor="say-as"
          >
            Say it like
            <Input
              id="say-as"
              value={say}
              maxLength={200}
              placeholder="win"
              onChange={(event) => setSay(event.target.value)}
            />
          </FieldLabel>
          <button
            type="submit"
            aria-label="Add the word"
            title="Add the word"
            disabled={!word.trim() || !say.trim() || entries === null}
            className={cn(STRONG, "size-9 px-0")}
          >
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} />
          </button>
        </form>
        {problem && (
          <p role="alert" className="text-ui-13 text-destructive">
            {problem}
          </p>
        )}
        <ul aria-label="Your words" className="-mx-2 max-h-72 overflow-y-auto">
          {entries?.map((entry) => (
            <li
              key={entry.word}
              className="flex items-center gap-3 rounded-[16px] py-1 pl-3 pr-1 text-ui-14 hover:bg-wash-5"
            >
              <span className="min-w-0 flex-1 truncate font-medium">
                {entry.word}
              </span>
              <span className="min-w-0 flex-1 truncate text-muted-foreground">
                {entry.say}
              </span>
              <SmallButton
                icon={Delete02Icon}
                label={`Remove ${entry.word}`}
                onClick={() =>
                  void save(entries.filter((old) => old !== entry))
                }
              />
            </li>
          ))}
        </ul>
        {entries?.length === 0 && (
          <p className="pb-1 text-ui-13 text-muted-foreground">
            No words yet. Names and places are the usual ones.
          </p>
        )}
      </DialogContent>
    </Dialog>
  );
}
