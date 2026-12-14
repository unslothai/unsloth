// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  PLUS_ITEM_DESCRIPTIONS,
  PlusItemText,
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
import { ejectCreateImage } from "./create-image-ready";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  useCreateImagePickerStore,
  useCreateImageStore,
} from "./stores/create-image-store";

/** The image tool is reached through tool calling, so a loaded model without it cannot ask for one. */
function useCreateImageDisabled(): boolean {
  return useChatRuntimeStore(
    (s) => !!s.params.checkpoint && !s.modelLoading && !s.supportsTools,
  );
}

const stop = (event: SyntheticEvent) => {
  event.stopPropagation();
  event.preventDefault();
};

/** Turns Create image off and unloads the image model. The model picker's eject: a red remove icon and
 *  "Eject" with its round hover wash. A span, not a button: it sits inside a menu row. */
export function CreateImageEject() {
  return (
    <span
      role="button"
      tabIndex={-1}
      title="Turn Create image off and unload the image model"
      aria-label="Eject image model"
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
      Eject
    </span>
  );
}

export function CreateImageMenuItem() {
  const t = useT();
  const disabled = useCreateImageDisabled();
  const enabled = useCreateImageStore((s) => s.enabled);
  const on = enabled && !disabled;
  return (
    <DropdownMenuItem
      disabled={disabled}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={(event) => {
        // On, or with no image model to draw on: the panel turns into the image model picker.
        if (!enabled && useChatRuntimeStore.getState().localImageModelReady) {
          useCreateImageStore.getState().setEnabled(true);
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
              ? "Choose or switch the image model"
              : PLUS_ITEM_DESCRIPTIONS.createImage
        }
      />
      {on ? (
        <span className="ml-auto flex shrink-0">
          <CreateImageEject />
        </span>
      ) : null}
    </DropdownMenuItem>
  );
}

/** Shown while Create image is on: a click opens the image model picker. Its glyph ejects, the way
 *  the MCP pill's glyph turns MCP off; collapsed to an icon, the whole pill opens the picker. */
export function CreateImagePill() {
  const disabled = useCreateImageDisabled();
  const enabled = useCreateImageStore((s) => s.enabled);
  if (!enabled) return null;
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={() => useCreateImagePickerStore.getState().setOpen(true)}
      className="composer-pill-btn"
      data-pill-label="Create image"
      data-active={disabled ? "false" : "true"}
      aria-label="Choose the image model for Create image"
    >
      <span
        role="button"
        tabIndex={-1}
        title="Turn Create image off and unload the image model"
        aria-label="Eject image model"
        className="composer-pill-glyph cursor-pointer"
        onPointerDown={(event) => {
          if (event.currentTarget.closest('[data-pill-compact="true"]')) return;
          event.stopPropagation();
        }}
        onClick={(event) => {
          if (event.currentTarget.closest('[data-pill-compact="true"]')) return;
          event.stopPropagation();
          void ejectCreateImage();
        }}
      >
        <HugeiconsIcon icon={ImageIcon} className="size-3.5" strokeWidth={2} />
        <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
      </span>
      <span>Create image</span>
    </button>
  );
}
