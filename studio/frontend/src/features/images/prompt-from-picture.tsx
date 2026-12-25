// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ScanImageIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Popover, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { COMPOSER_CHIP, ComposerPopover, PictureGrid } from "@/features/create";
import type { LibraryItem } from "@/features/library";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";

import {
  type DescribeModel,
  describeImage,
  listDescribeModels,
} from "./describe-image-api";

const DESCRIBE_IMAGE_SIDE = 1024;

interface Written {
  picture: string;
  /** What the prompt said before, for Undo. */
  before: string;
  writing: boolean;
}

/** Has a model that can see write the prompt, straight into the prompt box. */
export function usePromptFromPicture({
  active,
  generating,
  prompt,
  setPrompt,
}: {
  active: boolean;
  generating: boolean;
  prompt: string;
  setPrompt: (prompt: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [models, setModels] = useState<DescribeModel[] | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [written, setWritten] = useState<Written | null>(null);
  const run = useRef<AbortController | null>(null);
  // Everything put in the box here: streamed text can render after more has been sent.
  const mine = useRef(new Set([prompt]));
  const model = models?.find(({ id }) => id === picked) ?? models?.[0] ?? null;

  const shown = active && open;
  useEffect(() => {
    if (!shown) return;
    const request = new AbortController();
    void listDescribeModels(request.signal).then((found) => {
      if (!request.signal.aborted) setModels(found);
    });
    return () => request.abort();
  }, [shown]);
  useEffect(() => () => run.current?.abort(), []);
  // Typing, clearing or reusing another prompt ends the writing instead of being written over.
  useEffect(() => {
    if (mine.current.has(prompt)) return;
    mine.current = new Set([prompt]);
    run.current?.abort();
    setWritten(null);
  }, [prompt]);
  // Once used, it is the prompt like any other.
  useEffect(() => {
    if (generating) setWritten(null);
  }, [generating]);
  const put = (text: string) => {
    mine.current.add(text);
    setPrompt(text);
  };

  const write = async (picture: string, before = prompt) => {
    run.current?.abort();
    const request = new AbortController();
    run.current = request;
    mine.current = new Set([prompt]);
    // A dropped picture gets here without the list having been opened.
    const found = model ? null : await listDescribeModels(request.signal);
    if (request.signal.aborted) return;
    if (found) setModels(found);
    const writer = model ?? found?.[0];
    if (!writer) {
      setOpen(true);
      return;
    }
    setOpen(false);
    setWritten({ picture, before, writing: true });
    try {
      const small = await fitImageDataUrl(picture, DESCRIBE_IMAGE_SIDE);
      put(await describeImage(writer.id, small, request.signal, put));
      setWritten({ picture, before, writing: false });
    } catch (error) {
      if (request.signal.aborted) return;
      put(before);
      setWritten(null);
      toast.error("Could not write the prompt", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  };
  const undo = () => {
    run.current?.abort();
    if (written) put(written.before);
    setWritten(null);
  };
  const stop = () => {
    if (prompt === written?.before) return undo();
    run.current?.abort();
    setWritten((now) => now && { ...now, writing: false });
  };
  return {
    open: shown,
    setOpen,
    models,
    model,
    setModel: setPicked,
    written,
    writing: written?.writing ?? false,
    write,
    stop,
    undo,
  };
}

type PictureWriter = ReturnType<typeof usePromptFromPicture>;

export function PromptFromPictureButton({
  writer,
  onFile,
  onItem,
}: {
  writer: PictureWriter;
  onFile: (file: File) => void;
  onItem: (item: LibraryItem) => void;
}) {
  const button = useRef<HTMLButtonElement>(null);
  const navigate = useNavigate();
  const { models, model } = writer;
  return (
    <Popover open={writer.open} onOpenChange={writer.setOpen}>
      <PopoverTrigger asChild={true}>
        <Button
          ref={button}
          type="button"
          variant="ghost"
          disabled={writer.writing}
          className={COMPOSER_CHIP}
          title="Write a prompt from a picture"
        >
          <HugeiconsIcon
            icon={ScanImageIcon}
            strokeWidth={1.75}
            className="size-4"
          />
          <span className="@max-[46rem]/composer:sr-only">
            Prompt from picture
          </span>
        </Button>
      </PopoverTrigger>
      <ComposerPopover button={button} className="w-104 gap-3">
        <div className="px-1">
          <p className="text-ui-14 font-medium">
            Write a prompt from a picture
          </p>
          <p className="text-ui-13 text-muted-foreground">
            {models?.length === 0
              ? "This needs a model that can see pictures. Load one in Chat, or connect a provider such as OpenAI, Anthropic or Google Gemini."
              : "Pick one, and a prompt to recreate it is written for you."}
          </p>
        </div>
        {models === null ? (
          <Spinner className="mx-auto my-6 size-5" />
        ) : models.length === 0 ? (
          <div className="flex gap-2">
            <Button
              type="button"
              variant="secondary"
              className="flex-1 rounded-full"
              onClick={() => {
                writer.setOpen(false);
                void navigate({ to: "/chat" });
              }}
            >
              Open Chat
            </Button>
            <Button
              type="button"
              variant="secondary"
              className="flex-1 rounded-full"
              onClick={() => {
                writer.setOpen(false);
                useSettingsDialogStore.getState().openDialog("connections");
              }}
            >
              Connect a provider
            </Button>
          </div>
        ) : (
          <>
            <PictureGrid
              active={writer.open}
              kind="image"
              onFile={onFile}
              onPick={onItem}
            />
            <div className="flex items-center gap-2 px-1 text-ui-13 text-muted-foreground">
              <span className="shrink-0">Written by</span>
              <Select value={model?.id} onValueChange={writer.setModel}>
                <SelectTrigger
                  aria-label="Model that writes the prompt"
                  className="min-w-0 flex-1"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="create-menu">
                  {models.map((entry) => (
                    <SelectItem key={entry.id} value={entry.id}>
                      {`${entry.name} (${entry.provider ?? "this computer"})`}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            {model?.provider && (
              <p className="px-1 text-ui-12 text-muted-foreground">
                The picture is sent to {model.provider}.
              </p>
            )}
          </>
        )}
      </ComposerPopover>
    </Popover>
  );
}

const LINE_BUTTON = "h-8 rounded-full px-3 text-ui-13 font-medium";

/** Over the prompt while it is written, then until it is undone, typed into or used. */
export function PromptFromPictureLine({ writer }: { writer: PictureWriter }) {
  const { written } = writer;
  if (!written) return null;
  return (
    <div
      data-testid="images-described-prompt"
      className="create-rise flex min-w-0 items-center gap-2 p-1 text-ui-13"
    >
      <img
        src={written.picture}
        alt=""
        className="size-9 shrink-0 rounded-[10px] object-cover"
      />
      <output
        aria-live="polite"
        className="flex min-w-0 flex-1 items-center gap-2 text-muted-foreground"
      >
        {written.writing && <Spinner className="size-3.5 shrink-0" />}
        <span className="truncate">
          {written.writing
            ? "Writing a prompt from this picture…"
            : "Written from this picture"}
        </span>
      </output>
      {written.writing ? (
        <Button
          type="button"
          variant="ghost"
          className={LINE_BUTTON}
          onClick={writer.stop}
        >
          Stop
        </Button>
      ) : (
        <>
          <Button
            type="button"
            variant="ghost"
            className={LINE_BUTTON}
            onClick={() => void writer.write(written.picture, written.before)}
          >
            Rewrite
          </Button>
          <Button
            type="button"
            variant="ghost"
            className={LINE_BUTTON}
            onClick={writer.undo}
          >
            Undo
          </Button>
        </>
      )}
    </div>
  );
}
