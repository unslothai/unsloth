// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import { useT } from "@/i18n";
import { PauseIcon } from "@/lib/media-control-icons";
import { downloadFile } from "@/lib/native-files";
import { PlayIcon } from "@/lib/play-icon";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { LiveFence } from "../artifacts/html-fences";
import { getArtifactFilename } from "../artifacts/types";
import { chatFont, chatFontNow } from "./chat-font";
import { copyPicture, loadPicture, stillPicture } from "./drawing-picture";
import {
  drawingAddress,
  drawingMoves,
  type LiveColorSet,
  needsWhite,
  styledDrawing,
} from "./drawing-style";
import { type Drawing, readDrawing } from "./drawing-svg";
import { LiveActions, LiveButton } from "./live-actions";
import { liveColors, subscribeLiveColors } from "./live-colors";
import { LiveExpand, useExpansion } from "./live-expand";
import { liveNames } from "./live-names";
import { liveTitle } from "./live-text";

/** As high as an SVG preview. */
const MAX_HEIGHT = 512;
/** While the drawing is being written. */
const REDRAW_MS = 500;
/** No reply is wider. */
const MAX_REPLY_WIDTH = 1200;

type Size = Pick<Drawing, "viewBox" | "width">;
type Shown = { src: string; size: Size; card: boolean };

function widthInReply({ viewBox: [, , width, height], width: wanted }: Size): number {
  return Math.min(wanted, (MAX_HEIGHT * width) / height);
}

/** How wide a copy of the picture has to be to stay sharp where the picture is shown. */
function copyWidth(size: Size, picture: HTMLImageElement | null): number {
  const { width, height } = picture?.getBoundingClientRect() ?? { width: 0, height: 0 };
  const inBox = Math.min(width, (height * size.viewBox[2]) / size.viewBox[3]);
  return Math.ceil((inBox || Math.min(widthInReply(size), MAX_REPLY_WIDTH)) * window.devicePixelRatio);
}

/** The same for a picture that fills the window. */
function copyWidthInWindow({ viewBox: [, , width, height] }: Size): number {
  return Math.ceil(Math.min(window.innerWidth, (window.innerHeight * width) / height) * window.devicePixelRatio);
}

/** One picture from the drawing's first line to the finished one. */
export function LiveDrawing({
  fence,
  drawing,
  onCode,
  onUnreadable,
}: {
  fence: LiveFence;
  /** Null while it is being written. */
  drawing: Drawing | null;
  onCode: () => void;
  onUnreadable: () => void;
}) {
  const t = useT();
  const { page, white, still: calm } = useSyncExternalStore(subscribeLiveColors, liveColors, liveColors);
  const moves = useMemo(() => drawing !== null && drawingMoves(drawing), [drawing]);
  const onWhite = useMemo(() => drawing !== null && needsWhite(drawing), [drawing]);
  const [font, setFont] = useState(chatFontNow);
  useEffect(() => {
    let gone = false;
    void chatFont().then((now) => gone || setFont(now));
    return () => {
      gone = true;
    };
  }, []);
  const [choice, setChoice] = useState<"play" | "pause" | null>(null);
  const moving = moves && (choice === null ? !calm : choice === "play");
  const colors = onWhite ? white : page;
  // A finished drawing is there from the first render, so a chat doesn't jump when it opens.
  const [shown, setShown] = useState<Shown | null>(() =>
    drawing && moving === moves
      ? { src: drawingAddress(styledDrawing(drawing, colors, { font })), size: drawing, card: onWhite }
      : null,
  );
  /** The colours of the frame that Pause holds. */
  const [held, setHeld] = useState<LiveColorSet | null>(null);
  const expansion = useExpansion();
  const expanded = expansion.open;
  const picture = useRef<HTMLImageElement>(null);
  const frame = useRef<HTMLCanvasElement>(null);
  const frameInWindow = useRef<HTMLCanvasElement>(null);

  const latest = useRef({ source: fence.source, page, white, font, onUnreadable });
  useLayoutEffect(() => {
    latest.current = { source: fence.source, page, white, font, onUnreadable };
  });

  const writing = drawing === null;
  useEffect(() => {
    if (!writing) return;
    let gone = false;
    let timer = 0;
    let drawn = "";
    const draw = async () => {
      const { source, page, white, font } = latest.current;
      try {
        const part = source === drawn ? "unreadable" : readDrawing(source, true);
        drawn = source;
        if (typeof part !== "string") {
          const card = needsWhite(part);
          const src = await stillPicture(part, card ? white : page, copyWidth(part, picture.current), { font });
          if (!gone) setShown({ src, size: part, card });
        }
      } catch {
        // Half a drawing can be beyond repair. The last good picture stays.
      }
      if (!gone) timer = window.setTimeout(draw, REDRAW_MS);
    };
    void draw();
    return () => {
      gone = true;
      window.clearTimeout(timer);
    };
  }, [writing]);

  // A still picture is made for its size, so the full-window view gets one of its own.
  const still = moves && !moving ? (expanded ? "window" : "reply") : null;
  useEffect(() => {
    if (!drawing || held === colors) return;
    let gone = false;
    const prepare = async () => {
      if (still) return stillPicture(drawing, colors, copyWidth(drawing, picture.current), { font });
      const src = drawingAddress(styledDrawing(drawing, colors, { font }));
      await loadPicture(src);
      return src;
    };
    prepare().then(
      (src) => {
        if (gone) return;
        setShown((now) => (now?.src === src ? now : { src, size: drawing, card: onWhite }));
        setHeld(null);
      },
      () => gone || latest.current.onUnreadable(),
    );
    return () => {
      gone = true;
    };
  }, [drawing, colors, font, onWhite, still, held]);

  const pause = () => {
    // An image can't be stopped, so a copy of what it shows now covers it, also in the full-window view.
    if (drawing && picture.current && frame.current && frameInWindow.current) {
      const copies = [
        [frame.current, copyWidth(drawing, picture.current)],
        [frameInWindow.current, copyWidthInWindow(drawing)],
      ] as const;
      for (const [canvas, width] of copies) {
        copyPicture(picture.current, width, (width * drawing.viewBox[3]) / drawing.viewBox[2], canvas);
      }
      setHeld(colors);
    }
    setChoice("pause");
  };
  const play = () => {
    setHeld(null);
    setChoice("play");
  };

  const title = liveTitle(fence, liveNames());
  const size = drawing ?? shown?.size;
  if (!size) {
    return (
      <p className="shimmer text-muted-foreground text-sm motion-reduce:animate-none">
        {t("settings.voice.readAloud.preparingAction")}
      </p>
    );
  }
  const fill = cn("block size-full", expanded && "object-contain");
  const cover = (isShown: boolean) => ({
    hidden: !isShown,
    className: cn("absolute inset-0", fill, !isShown && "hidden"),
  });
  return (
    <>
      <LiveExpand title={title} expansion={expansion}>
        <div
          className={cn(
            "flex justify-center",
            (shown?.card ?? onWhite) && "rounded-xl bg-white p-4 ring-1 ring-black/10 dark:ring-white/10",
            expanded && "min-h-0 flex-1 rounded-none p-4 ring-0",
          )}
        >
          <div
            className={cn("relative", expanded && "size-full")}
            style={
              expanded
                ? undefined
                : { width: widthInReply(size), maxWidth: "100%", aspectRatio: `${size.viewBox[2]} / ${size.viewBox[3]}` }
            }
          >
            <img
              ref={picture}
              src={shown?.src}
              alt={title}
              draggable={false}
              onError={() => latest.current.onUnreadable()}
              // On a layer of its own, or each frame repaints the chat around it, which leaves black and
              // misplaced parts when a model has filled the graphics card.
              className={cn(fill, moving && "will-change-transform", (held || !shown) && "opacity-0")}
            />
            <canvas ref={frame} {...cover(held !== null && !expanded)} />
            <canvas ref={frameInWindow} {...cover(held !== null && expanded)} />
          </div>
        </div>
      </LiveExpand>
      <div className="aui-live-below">
        {drawing && (
          <LiveActions
            source={fence.source}
            onCode={onCode}
            onExpand={expansion.expand}
            onDownload={() =>
              downloadFile(
                styledDrawing(drawing, white, { file: true }),
                getArtifactFilename({ title }, "svg"),
                "image/svg+xml;charset=utf-8",
              )
            }
          >
            {moves && (
              <LiveButton
                label={moving ? t("browser.video.pause") : t("browser.video.play")}
                onClick={moving ? pause : play}
              >
                {moving ? (
                  <HugeiconsIcon icon={PauseIcon} className="size-3.5" />
                ) : (
                  <PlayIcon className="size-3.5" />
                )}
              </LiveButton>
            )}
          </LiveActions>
        )}
      </div>
    </>
  );
}
