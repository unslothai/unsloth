// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon, FilmRoll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";

import { StripDropLine } from "@/components/gallery-strip-reorder";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Progress } from "@/components/ui/progress";
import type { LibraryItem } from "@/features/library";
import { useLibraryThumbnail } from "@/features/library/hooks";
import { useLibraryStore } from "@/features/library/store";
import { useStripReorder } from "@/hooks/use-strip-reorder";
import { notifyGalleryChanged } from "@/lib/gallery-flags";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { type JoinAsk, type JoinPlan, joinClips, planJoin, useJoinClips } from "./join-clips";
import { movedAfter } from "./join-clips-order";

const close = () => useJoinClips.setState({ asked: null });
const reason = (error: unknown) => (error instanceof Error ? error.message : "The clips could not be joined.");

function Thumbnail({ item }: { item: LibraryItem }) {
  const { url } = useLibraryThumbnail(item, true);
  return url ? <img src={url} alt="" draggable={false} className="size-full object-cover" /> : null;
}

export default function JoinClipsDialog({ asked }: { asked: JoinAsk }) {
  const items = useLibraryStore((s) => s.items);
  const [ask, setAsk] = useState(asked);
  const [answer, setAnswer] = useState<{ ask: JoinAsk; plan?: JoinPlan; error?: string } | null>(null);
  const [part, setPart] = useState<number | null>(null);
  const running = useRef<AbortController | null>(null);
  const joining = part !== null;
  const { plan, error } = answer?.ask === ask ? answer : { plan: undefined, error: undefined };
  // Until the server answers, the clips before the first one are unknown.
  const clipIds = ask.withPrevious ? [] : ask.clipIds;

  useEffect(() => () => running.current?.abort(), []);
  useEffect(() => {
    if (!ask.withPrevious && ask.clipIds.length < 2) return;
    const asking = new AbortController();
    planJoin(ask, asking.signal).then(
      (found) => {
        if (asking.signal.aborted) return;
        if (ask.withPrevious) setAsk({ clipIds: found.clip_ids, withPrevious: false });
        else setAnswer({ ask, plan: found });
      },
      (failure) => !asking.signal.aborted && setAnswer({ ask, error: reason(failure) }),
    );
    return () => asking.abort();
  }, [ask]);

  const order = (next: string[]) => setAsk({ clipIds: next, withPrevious: false });
  const { stripProps, tileProps, cue, draggingId } = useStripReorder(
    joining ? null : (id, afterId) => order(movedAfter(clipIds, id, afterId)),
  );

  const join = async () => {
    const stop = new AbortController();
    running.current = stop;
    setPart(0);
    try {
      const video = await joinClips(clipIds, setPart, stop.signal);
      notifyGalleryChanged("videos");
      void useLibraryStore.getState().refresh();
      toast.success(video.prompt, { description: "It is the newest video in your gallery. The clips stay." });
      close();
    } catch (failure) {
      if (!stop.signal.aborted) setAnswer({ ask, error: reason(failure) });
    } finally {
      setPart(null);
    }
  };

  return (
    <Dialog open={true} onOpenChange={(open) => !open && !joining && close()}>
      <DialogContent className="sm:max-w-2xl" data-testid="join-clips">
        <DialogHeader>
          <DialogTitle>Join clips</DialogTitle>
          <DialogDescription>They play from left to right. Drag a clip to move it.</DialogDescription>
        </DialogHeader>
        <div
          {...stripProps}
          role="list"
          aria-label="Clips in order"
          className="flex min-h-24 min-w-0 gap-2.5 overflow-x-auto p-1.5"
        >
          {clipIds.map((id, index) => {
            const item = items.find((one) => one.id === `video:${id}`);
            const name = `Clip ${index + 1}${item ? `: ${item.media?.prompt || item.name}` : ""}`;
            return (
              <div
                key={id}
                {...(joining ? {} : tileProps(id))}
                role="listitem"
                // biome-ignore lint/a11y/noNoninteractiveTabindex: Alt and the arrow keys move the clip
                tabIndex={0}
                aria-label={name}
                aria-keyshortcuts="Alt+ArrowLeft Alt+ArrowRight"
                title={name}
                className={cn(
                  "relative h-24 w-36 shrink-0 rounded-lg bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  joining ? "opacity-60" : "cursor-grab",
                  draggingId === id && "opacity-40",
                )}
              >
                <div className="size-full overflow-hidden rounded-lg">{item && <Thumbnail item={item} />}</div>
                <span className="absolute bottom-1.5 left-1.5 rounded-full bg-black/60 px-2 py-0.5 text-xs font-medium text-white tabular-nums">
                  {index + 1}
                </span>
                {!joining && (
                  <button
                    type="button"
                    aria-label={`Remove clip ${index + 1}`}
                    onClick={() => order(clipIds.filter((other) => other !== id))}
                    className="absolute top-1.5 right-1.5 grid size-6 cursor-pointer place-items-center rounded-full bg-black/60 text-white outline-none hover:bg-black/80 focus-visible:ring-2 focus-visible:ring-white"
                  >
                    <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
                  </button>
                )}
                {cue?.id === id && <StripDropLine edge={cue.edge} />}
              </div>
            );
          })}
        </div>
        <div aria-live="polite" className="min-h-10 text-sm">
          {error ? (
            <p className="text-destructive">{error}</p>
          ) : plan ? (
            <>
              <p className="tabular-nums">
                {clipIds.length} clips, {plan.duration_s.toFixed(1)} s, {plan.width} × {plan.height} at {plan.fps} fps
              </p>
              {plan.note && <p className="text-muted-foreground">{plan.note}</p>}
            </>
          ) : (
            <p className="text-muted-foreground">
              {ask.withPrevious || clipIds.length > 1 ? "Reading the clips…" : "Joining needs at least two clips."}
            </p>
          )}
        </div>
        {joining && <Progress value={part * 100} aria-label="Joining clips" />}
        <DialogFooter>
          <Button variant="ghost" onClick={() => (joining ? running.current?.abort() : close())}>
            {joining ? "Stop" : "Cancel"}
          </Button>
          <Button variant="dark" disabled={!plan || joining} onClick={() => void join()}>
            <HugeiconsIcon icon={FilmRoll01Icon} strokeWidth={1.75} className="size-4" />
            {joining ? "Joining…" : "Join clips"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
