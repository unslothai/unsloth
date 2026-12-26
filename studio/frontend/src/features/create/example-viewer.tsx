// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PaintBoardIcon, TextFontIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { MediaViewer } from "@/components/media-viewer";
import { Button } from "@/components/ui/button";
import { neighbour } from "@/lib/strip-selection";

import { useCreateView } from "./create-store";

/** Shown while there is nothing made yet. */
export interface WallExample {
  id: string;
  name: string;
  src: string;
  /** The size to ask for, which is also its shape. */
  size: readonly [number, number];
  prompt: string;
  /** Only how it looks, for a subject of one's own. */
  style: string;
  /** The same picture after an edit. */
  versions?: readonly { src: string; change: string; prompt: string }[];
}

export type ExampleUse = "prompt" | "style";

const PREFIX = "example:";
/** What `viewing` holds while an example is open, which is not in the Library. */
export const exampleKey = (example: WallExample, version = 0) =>
  `${PREFIX}${example.id}:${version}`;
export const isExampleKey = (key: string | null) =>
  key?.startsWith(PREFIX) ?? false;

/** An example, large, with its words under it. */
export function ExampleViewer({
  examples,
  onUse,
}: {
  examples: readonly WallExample[];
  onUse: (example: WallExample, use: ExampleUse) => void;
}) {
  const viewing = useCreateView((s) => s.viewing);
  const setViewing = useCreateView((s) => s.setViewing);
  const open = examples.find(
    (example) =>
      isExampleKey(viewing) &&
      viewing?.slice(PREFIX.length).split(":")[0] === example.id,
  );
  // The one that is open stands with its versions, as in the Library's viewer.
  const pictures = examples.flatMap((example) => {
    const first = { example, key: exampleKey(example), change: "", ...example };
    if (example !== open) return [first];
    const edits = (example.versions ?? []).map((version, index) => ({
      example,
      key: exampleKey(example, index + 1),
      ...version,
    }));
    return [first, ...edits];
  });
  const shown = pictures.find(({ key }) => key === viewing);
  if (!shown) return null;
  const { example, key, src, change, prompt } = shown;
  const order = pictures.map((picture) => picture.key);
  const go = (delta: 1 | -1) => {
    const next = neighbour(order, key, delta);
    return next && next !== key ? () => setViewing(next) : undefined;
  };
  const use = (what: ExampleUse) => {
    setViewing(null);
    onUse({ ...example, prompt }, what);
  };
  return (
    <MediaViewer
      open={true}
      onOpenChange={() => setViewing(null)}
      title={example.name}
      media={true}
      noun="image"
      variant="lightbox"
      actions={{}}
      itemKey={key}
      gallery={{
        onPrevious: go(-1),
        onNext: go(1),
        items: pictures.map((picture) => ({
          id: picture.key,
          label: picture.change || picture.example.name,
          src: picture.src,
        })),
        onPick: setViewing,
      }}
      footer={
        <>
          <div className="min-w-0 flex-1">
            {change && (
              <p className="truncate text-ui-13 font-medium">{change}</p>
            )}
            <p className="line-clamp-3 text-pretty text-ui-13 leading-snug text-muted-foreground">
              {prompt}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-1.5 max-sm:w-full max-sm:*:flex-1">
            <Button
              type="button"
              variant="ghost"
              title="Its look, for a subject of your own"
              onClick={() => use("style")}
              className="h-9 gap-1.5 rounded-full bg-wash-8 px-3.5 text-ui-13 font-medium hover:bg-wash-10"
            >
              <HugeiconsIcon
                icon={PaintBoardIcon}
                strokeWidth={1.75}
                className="size-4"
              />
              Use style
            </Button>
            <Button
              type="button"
              onClick={() => use("prompt")}
              className="h-9 gap-1.5 rounded-full bg-foreground px-3.5 text-ui-13 font-medium text-background hover:bg-foreground hover:opacity-90"
            >
              <HugeiconsIcon
                icon={TextFontIcon}
                strokeWidth={1.75}
                className="size-4"
              />
              Use prompt
            </Button>
          </div>
        </>
      }
    >
      <img src={src} alt={change || example.name} draggable={false} />
    </MediaViewer>
  );
}
