// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Moves the Mac window with a dialog open. Part of the overlay, so the dialog's own buttons stay above it. */
export function ModalDragStrip() {
  return (
    <div
      data-tauri-drag-region={true}
      data-window-chrome=""
      aria-hidden="true"
      onClick={(event) => event.stopPropagation()}
      className="absolute inset-x-0 top-0 h-[var(--studio-mac-titlebar-height,0px)] select-none"
    />
  );
}
