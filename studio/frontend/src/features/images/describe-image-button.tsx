// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ImageIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";

import { ImageDropzone } from "@/components/image-dropzone";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { toast } from "@/lib/toast";

import { type DescribeModel, describeImage, listDescribeModels } from "./describe-image-api";

export function DescribeImageButton({
  active,
  stageImage,
  onUse,
  iconOnly = false,
}: {
  active: boolean;
  stageImage: (() => Promise<string>) | null;
  onUse: (prompt: string) => void;
  iconOnly?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [image, setImage] = useState<string | null>(null);
  const [models, setModels] = useState<DescribeModel[] | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [running, setRunning] = useState(false);
  const run = useRef<AbortController | null>(null);
  const shown = active && open;
  useEffect(() => {
    if (!shown) {
      run.current?.abort();
      return;
    }
    const request = new AbortController();
    void listDescribeModels(request.signal).then((found) => {
      if (!request.signal.aborted) setModels(found);
    });
    return () => request.abort();
  }, [shown]);

  const model = models?.find((m) => m.id === picked) ?? models?.[0] ?? null;
  const setSource = (next: string | null) => {
    run.current?.abort();
    setImage(next);
    setText("");
  };
  const describe = async () => {
    if (!image || !model) return;
    const request = new AbortController();
    run.current?.abort();
    run.current = request;
    setText("");
    setRunning(true);
    try {
      setText(await describeImage(model.id, image, request.signal, setText));
    } catch (error) {
      if (request.signal.aborted) return;
      toast.error("Could not describe the image", {
        description: error instanceof Error ? error.message : String(error),
      });
    } finally {
      if (run.current === request) {
        run.current = null;
        setRunning(false);
      }
    }
  };

  return (
    <Popover open={shown} onOpenChange={setOpen}>
      <PopoverTrigger asChild={true}>
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className={
            iconOnly
              ? "size-8 shrink-0 rounded-full p-0 text-muted-foreground hover:bg-accent hover:text-foreground"
              : "-my-1 h-7 gap-1 px-2 text-xs text-muted-foreground"
          }
          aria-label="Write a prompt from a picture"
          title="Write a prompt from a picture"
        >
          <HugeiconsIcon icon={ImageIcon} strokeWidth={1.75} className={iconOnly ? "size-icon" : "size-3.5"} />
          {!iconOnly && "From image"}
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        collisionPadding={12}
        className="flex max-h-[var(--radix-popover-content-available-height)] w-80 flex-col gap-3 overflow-y-auto"
      >
        <div>
          <p className="text-sm font-medium">Prompt from an image</p>
          <p className="text-xs text-muted-foreground">A chat model that can see looks at the picture and writes the prompt.</p>
        </div>
        {models !== null && models.length === 0 ? (
          <>
            <p className="text-xs text-muted-foreground">
              No model that can see images is available. Load a vision model in chat, or add a provider such as OpenAI,
              Anthropic or Google Gemini.
            </p>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              onClick={() => {
                setOpen(false);
                useSettingsDialogStore.getState().openDialog("connections");
              }}
            >
              Add a provider
            </Button>
          </>
        ) : (
          <>
            <ImageDropzone value={image} onChange={setSource} removeLabel="Remove image" />
            {!image && stageImage && (
              <Button
                type="button"
                size="sm"
                variant="secondary"
                onClick={() =>
                  void stageImage()
                    .then(setSource)
                    .catch(() => toast.error("Could not read the image"))
                }
              >
                Use the selected image
              </Button>
            )}
            {model && (
              <div className="grid gap-1.5">
                <Select value={model.id} onValueChange={setPicked} disabled={running}>
                  <SelectTrigger aria-label="Model" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {models?.map((m) => (
                      <SelectItem key={m.id} value={m.id}>
                        {m.provider ? `${m.name} (${m.provider})` : `${m.name} (this computer)`}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {model.provider && (
                  <p className="text-ui-11 leading-snug text-muted-foreground">The picture is sent to {model.provider}.</p>
                )}
              </div>
            )}
            {text && (
              <p
                data-testid="images-described-prompt"
                className="max-h-48 shrink-0 overflow-y-auto whitespace-pre-wrap rounded-lg bg-muted/50 p-2.5 text-xs"
              >
                {text}
              </p>
            )}
            <div className="flex justify-end gap-2">
              <Button
                type="button"
                size="sm"
                variant={text && !running ? "ghost" : "secondary"}
                disabled={!image || !model}
                onClick={() => (running ? run.current?.abort() : void describe())}
              >
                {running && <Spinner className="size-3.5" />}
                {running ? "Stop" : text ? "Try again" : "Describe"}
              </Button>
              {text && !running && (
                <Button
                  type="button"
                  size="sm"
                  onClick={() => {
                    onUse(text);
                    setOpen(false);
                  }}
                >
                  Use as prompt
                </Button>
              )}
            </div>
          </>
        )}
      </PopoverContent>
    </Popover>
  );
}
