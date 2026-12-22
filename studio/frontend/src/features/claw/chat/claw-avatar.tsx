// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Edit03Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useRef, useState } from "react";
import { toast } from "sonner";
import { create } from "zustand";
import { MascotImg, publicAssetUrl } from "@/components/mascot-img";
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { AvatarShapeToggle } from "@/features/profile/components/avatar-shape-toggle";
import { SLOTH_AVATARS } from "@/features/profile/sloth-avatars";
import { resizeImageFileToDataUrl } from "@/features/profile/utils/resize-image-file";
import { useT } from "@/i18n";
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

const TILE =
  "relative flex aspect-square items-center justify-center overflow-hidden rounded-[22%] bg-muted transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

/** The pencil on the big sloth opens the mascot sheet: preview, name, then a grid of mascots. */
export function ClawAvatarEditor({ name }: { name: string }): ReactElement {
  const t = useT();
  const image = useClawAvatar((state) => state.image);
  const shape = useClawAvatar((state) => state.shape);
  const set = useClawAvatar((state) => state.set);
  const [editingName, setEditingName] = useState(false);
  // Set by a cancel so the field's unmount blur doesn't save the discarded draft.
  const nameCancelled = useRef(false);
  const [open, setOpen] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const shapeLabel: Record<ClawAvatarShape, string> = {
    transparent: t("claw.avatar.transparent"),
    circle: t("settings.profile.avatarShapeCircle"),
    rounded: t("settings.profile.avatarShapeRounded"),
  };
  const sloths = SLOTH_AVATARS.map((path) => publicAssetUrl(path));
  const uploaded = image !== null && !sloths.includes(image) ? image : null;
  const pickFile = async (file: File | undefined) => {
    if (!file) return;
    try {
      set({ image: await resizeImageFileToDataUrl(file), shape: shape === "transparent" ? "circle" : shape });
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    }
  };
  const ring = (selected: boolean) => selected && "ring-2 ring-ring-strong ring-inset";
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (!next) setEditingName(false);
      }}
    >
      {/* The whole mascot opens the sheet too, not only the pencil. */}
      <button
        type="button"
        tabIndex={-1}
        aria-hidden={true}
        onClick={() => setOpen(true)}
        className="absolute inset-0 cursor-pointer rounded-full"
        data-claw-avatar-open=""
      />
      <DialogTrigger asChild={true}>
        <button
          type="button"
          aria-label={t("claw.avatar.options")}
          title={t("claw.avatar.options")}
          className="absolute right-[-6%] bottom-[-6%] flex size-7 items-center justify-center rounded-full border border-border bg-background text-foreground opacity-0 shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] transition group-hover/avatar:opacity-100 focus-visible:opacity-100 pointer-coarse:opacity-100 hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:border-transparent dark:bg-[color-mix(in_oklab,var(--background),white_18%)] dark:hover:bg-[color-mix(in_oklab,var(--background),white_26%)]"
          data-claw-avatar-edit=""
        >
          <HugeiconsIcon icon={Edit03Icon} strokeWidth={2} className="size-3.5" />
        </button>
      </DialogTrigger>
      <DialogContent
        className="max-h-[85vh] w-[calc(460px*var(--ui-space-scale,1))] max-w-[calc(100vw-2rem)] gap-0 overflow-y-auto overscroll-contain rounded-[28px] p-7 pt-10 [--scroll-radius:28px] [scrollbar-width:none]! [&::-webkit-scrollbar]:w-0! [&::-webkit-scrollbar]:hidden"
        data-claw-avatar-picker=""
        // Radix takes Escape in the capture phase, before the name field: while
        // renaming, Escape cancels the edit and keeps the sheet open.
        onEscapeKeyDown={(event) => {
          if (!editingName) return;
          event.preventDefault();
          nameCancelled.current = true;
          setEditingName(false);
        }}
      >
        <DialogTitle className="sr-only">{t("claw.avatar.change")}</DialogTitle>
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
        <div className="flex flex-col items-center">
          <span className="block size-24">
            <ClawAvatarImage />
          </span>
          {editingName ? (
            <ClawNameField name={name} onDone={() => setEditingName(false)} cancelled={nameCancelled} large={true} />
          ) : (
            <button
              type="button"
              onClick={() => {
                nameCancelled.current = false;
                setEditingName(true);
              }}
              title={t("claw.avatar.editName")}
              className="mt-4 cursor-text rounded-full px-3 font-heading text-ui-30 font-semibold tracking-[-0.02em] transition-colors hover:bg-nav-surface-hover"
            >
              {name}
            </button>
          )}
          <AvatarShapeToggle
            className="mt-4"
            label={t("settings.profile.avatarShape")}
            value={shape}
            onChange={(value) => set({ shape: value })}
            options={[
              { value: "transparent", label: shapeLabel.transparent },
              { value: "circle", label: shapeLabel.circle },
              { value: "rounded", label: shapeLabel.rounded },
            ]}
          />
        </div>
        <div className="mt-8 grid grid-cols-5 gap-2.5">
          <button
            type="button"
            onClick={() => fileInput.current?.click()}
            aria-label={t("settings.profile.uploadPhoto")}
            title={t("settings.profile.uploadPhoto")}
            className={cn(TILE, "text-muted-foreground")}
          >
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.5} className="size-8" />
          </button>
          {uploaded ? (
            <button type="button" onClick={() => set({ image: uploaded })} aria-pressed={true} className={cn(TILE, ring(true))}>
              <img src={uploaded} alt="" className="size-[78%] rounded-[18%] object-cover" />
            </button>
          ) : null}
          {SLOTH_AVATARS.map((path, index) => {
            const url = sloths[index];
            const selected = path === CLAW_SLOTH ? image === null : image === url;
            return (
              <button
                key={path}
                type="button"
                onClick={() => set({ image: path === CLAW_SLOTH ? null : url })}
                aria-pressed={selected}
                className={cn(TILE, ring(selected))}
              >
                <img src={url} alt="" loading="lazy" className="size-[82%] object-contain" />
              </button>
            );
          })}
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** The name, editable in place: Enter or leaving the field saves it to IDENTITY.md. */
export function ClawNameField({
  name,
  onDone,
  cancelled,
  large = false,
}: {
  name: string;
  onDone: () => void;
  cancelled?: { current: boolean };
  large?: boolean;
}): ReactElement {
  const t = useT();
  const [draft, setDraft] = useState(name);
  const done = useRef(false);
  const commit = () => {
    if (done.current || cancelled?.current) return;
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
      className={cn(
        "border-0 bg-transparent p-0 text-center font-heading font-semibold tracking-[-0.02em] caret-foreground shadow-none outline-none ring-0 focus:outline-none focus-visible:ring-0",
        large ? "mt-4 w-full text-ui-30" : "mt-3 w-full text-ui-20",
      )}
      data-claw-name-input=""
    />
  );
}
