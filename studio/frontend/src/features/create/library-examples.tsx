// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate } from "@tanstack/react-router";
import { useEffect } from "react";
import { create } from "zustand";

import { IMAGE_EXAMPLES } from "@/features/images/examples";
import type { LibraryItem } from "@/features/library/api";
import { Checkbox } from "@/components/ui/checkbox";
import { useCardSelection } from "@/features/library/components/card-selection";
import { Masonry } from "@/features/library/components/library-cards";
import { GLASS_CONTROL, OVERLAY_CONTROL } from "@/features/library/surface";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useLibraryStore } from "@/features/library/store";
import { blobToDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";
import { useImageEditHandoffStore } from "@/stores/image-edit-handoff";
import { useVideoStartHandoffStore } from "@/stores/video-start-handoff";

import { useCreateView } from "./create-store";
import {
  type ExampleMarks,
  keptExamples,
  useLoadedExampleMarks,
} from "./example-marks";
import {
  type ExampleUse,
  ExampleViewer,
  type WallExample,
} from "./example-viewer";
import { ExampleTile } from "./media-wall";

interface ExampleHandoff {
  pending: { example: WallExample; use: ExampleUse } | null;
}

export const useExampleHandoff = create<ExampleHandoff>(() => ({
  pending: null,
}));

const madeHere = ({ id, source, archived }: LibraryItem) =>
  id.startsWith("image:") && source === "generated" && !archived;

export function examplesFor(
  tab: string,
  items: readonly LibraryItem[],
  marks: ExampleMarks,
  matches: (example: WallExample) => boolean,
): readonly WallExample[] {
  const starred = tab === "favorites";
  if (!(starred || ["images", "suggested", "all"].includes(tab))) return [];
  if (!starred && items.some(madeHere)) return [];
  return keptExamples(IMAGE_EXAMPLES, marks).filter(
    (example) =>
      (!starred || marks[example.id] === "starred") && matches(example),
  );
}

export function useLibraryExamples(
  tab: string,
  wanted: boolean,
  matches: (example: WallExample) => boolean,
) {
  const { marks, loaded } = useLoadedExampleMarks(wanted);
  const items = useLibraryStore((s) => s.items);
  return wanted && loaded ? examplesFor(tab, items, marks, matches) : [];
}

/** What an example is called in the Library's selection. */
export const exampleSelectKey = (id: string) => `example:${id}`;

function LibraryExampleTile({
  example,
  onUse,
}: {
  example: WallExample;
  onUse: (example: WallExample, how: ExampleUse) => void;
}) {
  const t = useT();
  const select = useCardSelection(exampleSelectKey(example.id));
  return (
    <ExampleTile
      example={example}
      active={true}
      onUse={onUse}
      pick={
        select
          ? {
              on: select.selecting,
              ticked: select.selected,
              press: (event) => {
                const { shiftKey, metaKey, ctrlKey } = event;
                if (!(select.selecting || shiftKey || metaKey || ctrlKey))
                  return false;
                select.toggle(shiftKey);
                return true;
              },
              start: (
                <Checkbox
                  checked={false}
                  onClick={(event) => {
                    event.preventDefault();
                    select.toggle(event.shiftKey);
                  }}
                  aria-label={t("library.selectItem", { name: example.name })}
                  className={cn(
                    OVERLAY_CONTROL,
                    GLASS_CONTROL,
                    "absolute top-2.5 left-2.5 z-10 size-5.5 rounded-full border-0 opacity-0 transition-opacity group-hover/tile:opacity-100 focus-visible:opacity-100 pointer-coarse:opacity-100",
                  )}
                />
              ),
            }
          : undefined
      }
    />
  );
}

export function LibraryExamples({
  examples,
  pictures,
}: { examples: readonly WallExample[]; pictures: boolean }) {
  const navigate = useNavigate();
  const setViewing = useCreateView((s) => s.setViewing);
  useEffect(() => () => setViewing(null), [setViewing]);
  const use = async (example: WallExample, how: ExampleUse) => {
    if (how === "prompt" || how === "style") {
      useExampleHandoff.setState({ pending: { example, use: how } });
      return void navigate({ to: "/images" });
    }
    try {
      const answer = await fetch(example.src);
      if (!answer.ok) throw new Error(answer.statusText);
      // Named here: some systems serve .webp without a type.
      const dataUrl = await blobToDataUrl(
        new Blob([await answer.blob()], { type: "image/webp" }),
      );
      if (how === "edit") useImageEditHandoffStore.getState().offer(dataUrl);
      else useVideoStartHandoffStore.getState().offer({ dataUrl });
      void navigate({ to: how === "edit" ? "/images" : "/video" });
    } catch {
      toast.error("Could not open the example");
    }
  };
  const onUse = (example: WallExample, how: ExampleUse) =>
    void use(example, how);
  return (
    <div className="mt-6" data-testid="library-examples">
      <Masonry
        items={[...examples]}
        getKey={({ id }) => id}
        ratio={({ size: [width, height] }) => width / height}
        pictures={pictures}
        render={(example) => (
          <div
            className="relative"
            style={{ aspectRatio: `${example.size[0]} / ${example.size[1]}` }}
          >
            <LibraryExampleTile example={example} onUse={onUse} />
          </div>
        )}
      />
      <ExampleViewer examples={examples} onUse={onUse} />
    </div>
  );
}
