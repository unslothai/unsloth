// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  PLUS_ITEM_DESCRIPTIONS,
  PlusItemText,
  plusOffText,
} from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import {
  Cancel01Icon,
  ImageIcon,
  RemoveCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { SyntheticEvent } from "react";
import "./create-image.css";
import { connectedGeneratorForTurn, ejectCreateImage, turnOnCreateImage } from "./create-image-ready";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  connectedGeneratorName,
  useCreateImagePickerStore,
  useCreateImageStore,
} from "./stores/create-image-store";

function useCreateImageDisabled(): boolean {
  return useChatRuntimeStore(
    (s) =>
      !!s.params.checkpoint &&
      !s.modelLoading &&
      !s.supportsTools &&
      !s.supportsBuiltinImageGeneration,
  );
}

const stop = (event: SyntheticEvent) => {
  event.stopPropagation();
  event.preventDefault();
};

// A span, not a button: it sits inside a menu row.
export function CreateImageEject() {
  const connected = useCreateImageStore((s) => connectedGeneratorName(s) !== null);
  return (
    <span
      role="button"
      tabIndex={-1}
      title={connected ? "Turn Create image off" : "Turn Create image off and unload the image model"}
      aria-label={connected ? "Turn Create image off" : "Eject image model"}
      className="create-image-eject inline-flex h-[calc(22px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center gap-1.5 rounded-full px-2 text-ui-12 font-medium transition-colors hover:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
      onPointerDown={stop}
      onPointerUp={stop}
      onClick={(event) => {
        stop(event);
        void ejectCreateImage();
      }}
    >
      <HugeiconsIcon
        icon={RemoveCircleIcon}
        strokeWidth={1.75}
        className="size-3.5"
      />
      {connected ? "Turn off" : "Eject"}
    </span>
  );
}

export function CreateImageMenuItem() {
  const t = useT();
  const disabled = useCreateImageDisabled();
  const enabled = useCreateImageStore((s) => s.enabled);
  const hosted = useChatRuntimeStore((s) => s.supportsBuiltinImageGeneration);
  const on = enabled && !disabled;
  return (
    <DropdownMenuItem
      disabled={disabled}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={(event) => {
        // A hosted image model brings its own image_generation: nothing to pick or load.
        if (hosted) {
          if (enabled) useCreateImageStore.getState().setEnabled(false);
          else turnOnCreateImage();
          return;
        }
        if (!enabled && connectedGeneratorForTurn()) {
          turnOnCreateImage();
          return;
        }
        // A resident video model renders too (generate_video), with no image model to pick.
        const runtime = useChatRuntimeStore.getState();
        if (!enabled && (runtime.localImageModelReady || runtime.localVideoModelReady)) {
          turnOnCreateImage();
          return;
        }
        event.preventDefault();
        useCreateImagePickerStore.getState().setOpen(true);
      }}
    >
      <HugeiconsIcon icon={ImageIcon} strokeWidth={2} />
      <PlusItemText
        label={t("settings.chat.menu.createImage")}
        description={
          disabled
            ? "Needs a model with tool calling"
            : on
              ? hosted
                ? plusOffText("Create image")
                : "Choose or switch the image model"
              : PLUS_ITEM_DESCRIPTIONS.createImage
        }
      />
      {on && !hosted ? (
        <span className="ml-auto flex shrink-0">
          <CreateImageEject />
        </span>
      ) : null}
    </DropdownMenuItem>
  );
}

export function CreateImagePill() {
  const disabled = useCreateImageDisabled();
  const enabled = useCreateImageStore((s) => s.enabled);
  const hosted = useChatRuntimeStore((s) => s.supportsBuiltinImageGeneration);
  const connected = useCreateImageStore(connectedGeneratorName);
  if (!enabled) return null;
  const turnOff = () => {
    if (hosted) useCreateImageStore.getState().setEnabled(false);
    else void ejectCreateImage();
  };
  const offLabel = hosted || connected
    ? "Turn Create image off"
    : "Turn Create image off and unload the image model";
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={() => {
        if (hosted) turnOff();
        else useCreateImagePickerStore.getState().setOpen(true);
      }}
      className="composer-pill-btn"
      data-pill-label={!hosted && connected ? `Image: ${connected}` : "Image"}
      data-active={disabled ? "false" : "true"}
      aria-label={hosted ? offLabel : "Choose the image model for Create image"}
    >
      <span
        role="button"
        tabIndex={-1}
        title={offLabel}
        aria-label={hosted || connected ? offLabel : "Eject image model"}
        className="composer-pill-glyph cursor-pointer"
        onPointerDown={(event) => {
          if (event.currentTarget.closest('[data-pill-compact="true"]')) return;
          event.stopPropagation();
        }}
        onClick={(event) => {
          if (event.currentTarget.closest('[data-pill-compact="true"]')) return;
          event.stopPropagation();
          turnOff();
        }}
      >
        <HugeiconsIcon icon={ImageIcon} className="size-[calc(15px*var(--ui-space-scale,1))]" strokeWidth={2} />
        <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
      </span>
      <span className="max-w-[calc(9rem*var(--ui-space-scale,1))] truncate">{(!hosted && connected) || "Image"}</span>
    </button>
  );
}
