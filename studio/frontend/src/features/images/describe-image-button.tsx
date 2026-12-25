// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DiceFaces03Icon, ScanImageIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";

import { ImageDropzone } from "@/components/image-dropzone";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Popover } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { COMPOSER_CHIP, ComposerPopover } from "@/features/create";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { BulbIcon } from "@/lib/bulb-icon";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { type DescribeModel, describeImage, listDescribeModels } from "./describe-image-api";

/** Both ways to fill an empty prompt, behind one button. */
export function PromptIdeas({
  active,
  onExample,
  stageImage,
  onUse,
  given,
  open,
  onOpenChange: setOpen,
}: {
  active: boolean;
  onExample: () => void;
  stageImage: (() => Promise<string>) | null;
  onUse: (prompt: string) => void;
  given: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const [image, setImage] = useState<string | null>(null);
  const [models, setModels] = useState<DescribeModel[] | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [running, setRunning] = useState(false);
  const run = useRef<AbortController | null>(null);
  const button = useRef<HTMLButtonElement>(null);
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
  const [taken, setTaken] = useState<string | null>(null);
  if (given !== taken) {
    setTaken(given);
    if (given) {
      setImage(given);
      setText("");
    }
  }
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
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <Button ref={button} type="button" variant="ghost" className={cn(COMPOSER_CHIP, "order-last")}>
            <BulbIcon className="size-4" />
            Ideas
            <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 text-muted-foreground" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          side="top"
          align="start"
          sideOffset={8}
          // Focus back on the button would count as leaving the popover it just opened.
          onCloseAutoFocus={(event) => event.preventDefault()}
          className="w-max"
        >
          <DropdownMenuItem onSelect={onExample}>
            <HugeiconsIcon icon={DiceFaces03Icon} strokeWidth={1.75} className="size-icon" />
            Try an example prompt
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => setOpen(true)}>
            <HugeiconsIcon icon={ScanImageIcon} strokeWidth={1.75} className="size-icon" />
            Write a prompt from a picture
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <ComposerPopover button={button} className="gap-3">
        <div>
          <p className="text-sm font-medium">Prompt from a picture</p>
          <p className="text-xs text-muted-foreground">A chat model that can see looks at it and writes the prompt.</p>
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
      </ComposerPopover>
    </Popover>
  );
}
