// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useEffect, useState } from "react";

import {
  nativeAttachmentIntentToFile,
  registerNativeAttachmentPath,
  useNativeDropTarget,
  watchNativeDrag,
} from "@/features/native-intents";
import { GALLERY_ITEM_DRAG_TYPE } from "@/hooks/use-strip-reorder";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export interface DropTarget {
  id: string;
  label: string;
  icon: IconSvgElement;
}

export interface DroppedPicture {
  galleryId?: string;
  file?: File;
}

/** Firefox names no type until the drop, so there any file counts. */
export function dragsPicture(data: DataTransfer | null): boolean {
  if (!data) return false;
  if (data.types.includes(GALLERY_ITEM_DRAG_TYPE)) return true;
  if (!data.types.includes("Files")) return false;
  const files = [...data.items].filter((item) => item.kind === "file");
  return (
    files.length === 0 ||
    files.some((item) => item.type === "" || item.type.startsWith("image/"))
  );
}

// Dragover repeats while a drag goes on, at worst every 350 ms; there is no other sign that it left the window.
const DRAG_IDLE_MS = 600;

function Zone({
  target,
  onTake,
}: {
  target: DropTarget;
  onTake: (picture: DroppedPicture) => void;
}) {
  const [over, setOver] = useState(false);
  const native = useNativeDropTarget({
    onDragOver: setOver,
    onDrop: ([path]) => void takeNative(path, onTake),
  });
  return (
    <div
      ref={native}
      data-drop={target.id}
      onDragOver={(event) => {
        event.preventDefault();
        event.dataTransfer.dropEffect = "copy";
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(event) => {
        event.preventDefault();
        event.stopPropagation();
        const galleryId = event.dataTransfer.getData(GALLERY_ITEM_DRAG_TYPE);
        const file = [...event.dataTransfer.files].find((entry) =>
          entry.type.startsWith("image/"),
        );
        if (galleryId || file)
          onTake({ galleryId: galleryId || undefined, file });
      }}
      className={cn(
        "flex min-w-0 flex-1 flex-col items-center justify-center gap-2 rounded-[20px] text-ui-13 font-medium transition-colors [&>*]:pointer-events-none",
        over
          ? "bg-control-accent text-control-accent-foreground"
          : "bg-wash-5 text-foreground/85",
      )}
    >
      <HugeiconsIcon icon={target.icon} strokeWidth={1.75} className="size-5" />
      <span className="max-w-full truncate px-2">{target.label}</span>
    </div>
  );
}

const PICTURE_NAME = /\.(png|jpe?g|webp)$/i;

async function takeNative(
  path: string | undefined,
  onTake: (picture: DroppedPicture) => void,
) {
  if (!(path && PICTURE_NAME.test(path))) {
    toast.error("Drop a PNG, JPEG or WebP picture here");
    return;
  }
  try {
    const intent = await registerNativeAttachmentPath(path);
    onTake({ file: await nativeAttachmentIntentToFile(intent) });
  } catch (error) {
    toast.error("Could not read the picture", {
      description: error instanceof Error ? error.message : undefined,
    });
  }
}

/** While a picture is dragged anywhere on the page, the prompt bar offers what to do with it. */
export function ComposerDrop({
  active,
  targets,
  onDrop,
}: {
  active: boolean;
  targets: readonly DropTarget[];
  onDrop: (target: string, picture: DroppedPicture) => void;
}) {
  const [dragging, setDragging] = useState(false);
  useEffect(() => {
    if (!active) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const end = () => {
      clearTimeout(timer);
      setDragging(false);
    };
    const show = () => {
      setDragging(true);
      clearTimeout(timer);
      timer = setTimeout(end, DRAG_IDLE_MS);
    };
    const move = (event: globalThis.DragEvent) =>
      dragsPicture(event.dataTransfer) && show();
    window.addEventListener("dragover", move);
    window.addEventListener("drop", end);
    window.addEventListener("dragend", end);
    const stopNative = watchNativeDrag((over) => {
      clearTimeout(timer);
      setDragging(over);
    });
    return () => {
      end();
      stopNative();
      window.removeEventListener("dragover", move);
      window.removeEventListener("drop", end);
      window.removeEventListener("dragend", end);
    };
  }, [active]);
  if (!dragging || targets.length === 0) return null;
  return (
    <div
      data-testid="composer-drop"
      className="create-pop absolute inset-0 z-30 flex gap-2 rounded-[inherit] bg-card p-2.5"
    >
      {targets.map((target) => (
        <Zone
          key={target.id}
          target={target}
          onTake={(picture) => {
            setDragging(false);
            onDrop(target.id, picture);
          }}
        />
      ))}
    </div>
  );
}
