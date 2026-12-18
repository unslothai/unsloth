// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Edit03Icon, PencilEdit02Icon, Upload01Icon, UserCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useRef, useState } from "react";
import { toast } from "sonner";
import { create } from "zustand";
import { MascotImg, publicAssetUrl } from "@/components/mascot-img";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { SLOTH_AVATARS } from "@/features/profile/sloth-avatars";
import { resizeImageFileToDataUrl } from "@/features/profile/utils/resize-image-file";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { getClawFile, saveClawFile } from "../api";
import { refreshClawStatus } from "../store";

export const CLAW_SLOTH = "Sloth emojis/sloth pc square.png";
const STORAGE_KEY = "unsloth_claw_avatar";
const NAME_LINE = /^\s*[-*]?\s*\**name\**\s*:.*$/im;

export type ClawAvatarShape = "transparent" | "circle" | "rounded";
type ClawAvatarState = { image: string | null; shape: ClawAvatarShape };

function read(): ClawAvatarState {
  try {
    const parsed = JSON.parse(globalThis.localStorage?.getItem(STORAGE_KEY) ?? "null") as Partial<ClawAvatarState> | null;
    const shape = parsed?.shape === "circle" || parsed?.shape === "rounded" ? parsed.shape : "transparent";
    return { image: typeof parsed?.image === "string" ? parsed.image : null, shape };
  } catch {
    return { image: null, shape: "transparent" };
  }
}

/** The mascot is this browser's choice, like the profile picture: nothing on the server changes. */
export const useClawAvatar = create<ClawAvatarState & { set: (patch: Partial<ClawAvatarState>) => void }>(
  (setState, get) => ({
    ...read(),
    set: (patch) => {
      setState(patch);
      const { image, shape } = get();
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ image, shape }));
      } catch {
        toast.error("Couldn't save the avatar in this browser");
      }
    },
  }),
);

/** The chosen mascot in its shape; the default sloth sits on the page with no backing. */
export function ClawAvatarImage({ className }: { className?: string }): ReactElement {
  const image = useClawAvatar((state) => state.image);
  const shape = useClawAvatar((state) => state.shape);
  const framed = shape !== "transparent";
  return (
    <span
      className={cn(
        "block size-full",
        framed && "overflow-hidden bg-muted",
        shape === "circle" && "rounded-full",
        shape === "rounded" && "rounded-[22%]",
        className,
      )}
    >
      {image ? (
        <img src={image} alt="" className={cn("size-full", framed ? "object-cover" : "object-contain")} draggable={false} />
      ) : (
        <MascotImg src={CLAW_SLOTH} className={cn("size-full", framed ? "scale-110 object-cover" : "object-contain")} />
      )}
    </span>
  );
}

/** IDENTITY.md holds the name; the first "Name:" line changes, or one is added under the title. */
export function withIdentityName(text: string, name: string): string {
  const line = `- Name: ${name}`;
  if (NAME_LINE.test(text)) return text.replace(NAME_LINE, line);
  const lines = text.split("\n");
  const at = lines[0]?.startsWith("#") ? 1 : 0;
  lines.splice(at, 0, at ? `\n${line}` : line);
  return lines.join("\n");
}

async function saveName(name: string): Promise<void> {
  const file = await getClawFile("IDENTITY.md");
  await saveClawFile("IDENTITY.md", withIdentityName(file.text, name), file.etag);
  await refreshClawStatus();
}

const SHAPES: ClawAvatarShape[] = ["transparent", "circle", "rounded"];

/** The pencil on the big sloth: change the mascot, or rename. */
export function ClawAvatarEditor({ onEditName }: { onEditName: () => void }): ReactElement {
  const t = useT();
  const image = useClawAvatar((state) => state.image);
  const shape = useClawAvatar((state) => state.shape);
  const set = useClawAvatar((state) => state.set);
  const [view, setView] = useState<"menu" | "avatar">("menu");
  const fileInput = useRef<HTMLInputElement>(null);
  const shapeLabel: Record<ClawAvatarShape, string> = {
    transparent: t("claw.avatar.transparent"),
    circle: t("settings.profile.avatarShapeCircle"),
    rounded: t("settings.profile.avatarShapeRounded"),
  };
  const pickFile = async (file: File | undefined) => {
    if (!file) return;
    try {
      set({ image: await resizeImageFileToDataUrl(file), shape: shape === "transparent" ? "circle" : shape });
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    }
  };
  return (
    <DropdownMenu onOpenChange={(open) => (open ? setView("menu") : undefined)}>
      <input
        ref={fileInput}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/gif"
        className="sr-only"
        onChange={(event) => {
          void pickFile(event.target.files?.[0]);
          event.target.value = "";
        }}
      />
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={t("claw.avatar.options")}
          title={t("claw.avatar.options")}
          className="absolute right-[-6%] bottom-[-6%] flex size-8 items-center justify-center rounded-full border border-border bg-background text-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]"
          data-claw-avatar-edit=""
        >
          <HugeiconsIcon icon={Edit03Icon} strokeWidth={2} className="size-4" />
        </button>
      </DropdownMenuTrigger>
      {view === "menu" ? (
        <DropdownMenuContent align="center" className="menu-soft-surface w-52 rounded-2xl border-0 ring-0">
          <DropdownMenuItem
            onSelect={(event) => {
              event.preventDefault();
              setView("avatar");
            }}
          >
            <HugeiconsIcon icon={UserCircleIcon} strokeWidth={1.75} className="size-4" />
            {t("claw.avatar.change")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => window.setTimeout(onEditName, 0)}>
            <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} className="size-4" />
            {t("claw.avatar.editName")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      ) : (
        <DropdownMenuContent
          align="center"
          className="menu-soft-surface flex w-[calc(360px*var(--ui-space-scale,1))] flex-col gap-4 rounded-2xl border-0 p-4 ring-0"
          data-claw-avatar-picker=""
        >
        <div className="flex items-center justify-between gap-3">
          <span className="text-ui-11 font-medium uppercase tracking-wide text-muted-foreground">
            {t("settings.profile.avatarShape")}
          </span>
          <div className="hub-tab-toggle flex h-8 shrink-0 items-center rounded-full">
            {SHAPES.map((value) => (
              <button
                key={value}
                type="button"
                onClick={() => set({ shape: value })}
                aria-pressed={shape === value}
                className={cn(
                  "relative inline-flex h-8 items-center justify-center rounded-full px-3 text-ui-13 font-medium transition-colors",
                  shape === value ? "bg-background text-foreground shadow-sm dark:bg-[rgb(255_255_255_/_0.12)]" : "text-muted-foreground hover:text-foreground",
                )}
              >
                {shapeLabel[value]}
              </button>
            ))}
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Button type="button" variant="outline" onClick={() => fileInput.current?.click()} className="w-fit gap-2 rounded-full text-sm">
            <HugeiconsIcon icon={Upload01Icon} strokeWidth={2} className="size-4" />
            {t("settings.profile.uploadPhoto")}
          </Button>
          <Button
            type="button"
            variant="ghost"
            onClick={() => set({ image: null, shape: "transparent" })}
            disabled={image === null && shape === "transparent"}
            aria-label={t("settings.profile.removePhoto")}
            title={t("settings.profile.removePhoto")}
            className="size-9 shrink-0 rounded-full p-0 text-muted-foreground"
          >
            <HugeiconsIcon icon={TrashIcon} strokeWidth={2} className="size-4" />
          </Button>
        </div>
        <div className="flex flex-col gap-2">
          <span className="text-ui-11 font-medium uppercase tracking-wide text-muted-foreground">
            {t("settings.profile.chooseSloth")}
          </span>
          <div className="grid grid-cols-7 gap-2">
            {SLOTH_AVATARS.map((path) => {
              const url = publicAssetUrl(path);
              const selected = path === CLAW_SLOTH ? image === null : image === url;
              return (
                <button
                  key={path}
                  type="button"
                  onClick={() => set({ image: path === CLAW_SLOTH ? null : url })}
                  aria-pressed={selected}
                  className={cn(
                    "relative aspect-square overflow-hidden rounded-full bg-muted ring-1 ring-border hover:ring-ring focus-visible:outline-none focus-visible:ring-ring",
                    selected && "ring-2 ring-ring-strong hover:ring-ring-strong",
                  )}
                >
                  <img src={url} alt="" loading="lazy" className="size-full object-cover" />
                </button>
              );
            })}
          </div>
        </div>
        </DropdownMenuContent>
      )}
    </DropdownMenu>
  );
}

/** The name, editable in place: Enter or leaving the field saves it to IDENTITY.md. */
export function ClawNameField({ name, onDone }: { name: string; onDone: () => void }): ReactElement {
  const t = useT();
  const [draft, setDraft] = useState(name);
  const done = useRef(false);
  const commit = () => {
    if (done.current) return;
    done.current = true;
    const next = draft.trim().slice(0, 60);
    onDone();
    if (!next || next === name) return;
    saveName(next).catch((error: unknown) =>
      toast.error(t("claw.avatar.nameFailed"), { description: error instanceof Error ? error.message : String(error) }),
    );
  };
  return (
    <input
      // biome-ignore lint/a11y/noAutofocus: the field opens because the user chose Edit name.
      autoFocus={true}
      value={draft}
      maxLength={60}
      aria-label={t("claw.avatar.editName")}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit();
        if (event.key === "Escape") {
          done.current = true;
          onDone();
        }
      }}
      className="mt-3 w-48 rounded-full bg-muted px-3 py-1 text-center font-heading text-ui-20 font-semibold tracking-[-0.02em] outline-none focus-visible:ring-1 focus-visible:ring-ring"
      data-claw-name-input=""
    />
  );
}
