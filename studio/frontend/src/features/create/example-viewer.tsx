// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Edit03Icon,
  FlimSlateIcon,
  PaintBoardIcon,
  TextFontIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

import { MediaViewer } from "@/components/media-viewer";
import { Button } from "@/components/ui/button";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { BookmarkIcon } from "@/lib/hugeicons-derived";
import { downloadUrl, isDownloadCancelled } from "@/lib/native-files";
import { neighbour } from "@/lib/strip-selection";
import { toast } from "@/lib/toast";

import { useCreateView } from "./create-store";
import { useSavedPrompt } from "./saved-prompts";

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

export type ExampleUse = "prompt" | "style" | "edit" | "video";

const PREFIX = "example:";
/** What `viewing` holds while an example is open, which is not in the Library. */
export const exampleKey = (example: WallExample, version = 0) =>
  `${PREFIX}${example.id}:${version}`;
export const isExampleKey = (key: string | null) =>
  key?.startsWith(PREFIX) ?? false;

export function downloadExample({ src, id }: Pick<WallExample, "src" | "id">) {
  void downloadUrl(src, `${id}.webp`).catch((error) => {
    if (!isDownloadCancelled(error)) toast.error("Could not download it");
  });
}

export function useExampleStar(id: string | undefined) {
  const favorite = useCreateView((s) =>
    id ? s.starredExamples.includes(id) : false,
  );
  const toggle = () => {
    const { starredExamples: all, setExamples } = useCreateView.getState();
    if (!id) return;
    setExamples({
      starredExamples: favorite
        ? all.filter((one) => one !== id)
        : [...all, id],
    });
    toast.success(favorite ? "Removed from favorites" : "Added to favorites");
  };
  return { favorite, toggle };
}

export function removeExample(id: string) {
  const { removedExamples, starredExamples, setExamples } =
    useCreateView.getState();
  setExamples({
    removedExamples: [...removedExamples, id],
    starredExamples: starredExamples.filter((one) => one !== id),
  });
  toast("Example removed", {
    action: {
      label: "Undo",
      onClick: () => setExamples({ removedExamples, starredExamples }),
    },
  });
}

function Entry({
  icon,
  label,
  onClick,
}: { icon: IconSvgElement; label: string; onClick: () => void }) {
  return (
    <DropdownMenuItem onClick={onClick}>
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />
      {label}
    </DropdownMenuItem>
  );
}

/** What an example's menu starts with. Open, it has buttons for the words and Edit already. */
export function ExampleEntries({
  example,
  open = false,
  onUse,
}: {
  example: WallExample;
  open?: boolean;
  onUse: (example: WallExample, use: ExampleUse) => void;
}) {
  const { saved, toggle } = useSavedPrompt(example.prompt);
  const use = (what: ExampleUse) => () => onUse(example, what);
  return (
    <>
      {!open && (
        <Entry icon={Edit03Icon} label="Edit image" onClick={use("edit")} />
      )}
      <Entry icon={FlimSlateIcon} label="Make a video" onClick={use("video")} />
      {!open && (
        <>
          <Entry
            icon={TextFontIcon}
            label="Use prompt"
            onClick={use("prompt")}
          />
          <Entry
            icon={PaintBoardIcon}
            label="Use style"
            onClick={use("style")}
          />
        </>
      )}
      <Entry
        icon={BookmarkIcon}
        label={saved ? "Remove from saved prompts" : "Save prompt"}
        onClick={() => void toggle("image")}
      />
    </>
  );
}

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
  const star = useExampleStar(open?.id);
  if (!shown) return null;
  const { example, key, src, change, prompt } = shown;
  const order = pictures.map((picture) => picture.key);
  const go = (delta: 1 | -1) => {
    const next = neighbour(order, key, delta);
    return next && next !== key ? () => setViewing(next) : undefined;
  };
  const picture = { ...example, prompt, src };
  const use = (what: ExampleUse) => {
    setViewing(null);
    onUse(picture, what);
  };
  return (
    <MediaViewer
      open={true}
      onOpenChange={() => setViewing(null)}
      title={example.name}
      media={true}
      noun="image"
      variant="lightbox"
      actions={{
        onEdit: () => use("edit"),
        onDownload: () => downloadExample(picture),
        favorite: star.favorite,
        onToggleFavorite: star.toggle,
        onDelete: () => {
          setViewing(null);
          removeExample(example.id);
        },
        deleteLabel: "Remove example",
      }}
      moreItems={
        <ExampleEntries
          example={picture}
          open={true}
          onUse={(_, what) => use(what)}
        />
      }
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
              className="h-9 rounded-full bg-wash-8 px-4 text-ui-13 font-medium hover:bg-wash-10"
            >
              Use style
            </Button>
            <Button
              type="button"
              onClick={() => use("prompt")}
              className="h-9 rounded-full bg-foreground px-4 text-ui-13 font-medium text-background hover:bg-foreground hover:opacity-90"
            >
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
