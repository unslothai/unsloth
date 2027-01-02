// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type TranslationKey, getLocale, translate } from "@/i18n";
import { isChatWindow, isTauri } from "@/lib/api-base";
import { toast } from "@/lib/toast";

export type SavedFile = {
  id: string;
  name: string;
  folder: string;
  count: number;
  openable: boolean;
};

const SAVED_FILE_TOAST_MS = 5000;
const shown = new Map<string, string>();
let serial = 0;

function shortName(name: string): string {
  const letters = [...name];
  return letters.length <= 23
    ? name
    : `${letters.slice(0, 12).join("")}…${letters.slice(-10).join("")}`;
}

async function run(command: string, { id, name }: SavedFile): Promise<void> {
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke(command, { id });
  } catch (error) {
    const moved = String(error).includes("moved or deleted");
    toast.error(
      moved
        ? translate("browser.downloads.missing", {}, getLocale())
        : translate("browser.downloads.openFailed", { name }, getLocale()),
      moved ? { description: name } : undefined,
    );
  }
}

export function showSavedFile(file: SavedFile): void {
  const earlier = shown.get(file.id);
  shown.delete(file.id);
  if (earlier) toast.dismiss(earlier);

  const toastId = `saved-file-${++serial}`;
  const forget = () => {
    if (shown.get(file.id) === toastId) shown.delete(file.id);
  };
  const t = (key: TranslationKey, values = {}) =>
    translate(key, values, getLocale());
  const { name, folder, count } = file;
  const title =
    count > 1
      ? t("savedFile.many", { count, folder })
      : shown.size > 0
        ? t("savedFile.named", { name: shortName(name), folder })
        : t("savedFile.copy", { folder });
  shown.set(file.id, toastId);
  const button = (label: TranslationKey, command: string) => ({
    label: t(label),
    onClick: () => {
      forget();
      void run(command, file);
    },
  });
  const reveal = button("linkMenu.revealFolder", "saved_file_reveal");
  toast(title, {
    id: toastId,
    duration: SAVED_FILE_TOAST_MS,
    ...(isChatWindow
      ? {}
      : file.openable
      ? {
          className: "toast-action-pair",
          action: button("browser.downloads.open", "saved_file_open"),
          cancel: reveal,
        }
      : { action: reveal }),
    onDismiss: forget,
    onAutoClose: forget,
  });
}

/** Desktop only: a web page cannot open the downloads folder. */
export function listenForSavedFiles(): () => void {
  if (isChatWindow) {
    const show = (event: Event) => showSavedFile((event as CustomEvent<SavedFile>).detail);
    window.addEventListener("file-saved", show);
    return () => window.removeEventListener("file-saved", show);
  }
  if (!isTauri) return () => undefined;
  let stopped = false;
  let unlisten: (() => void) | undefined;
  void import("@tauri-apps/api/event")
    .then(({ listen }) =>
      listen<SavedFile>("file-saved", ({ payload }) => showSavedFile(payload)),
    )
    .then((stop) => {
      if (stopped) stop();
      else unlisten = stop;
    })
    .catch(() => undefined);
  return () => {
    stopped = true;
    unlisten?.();
  };
}
