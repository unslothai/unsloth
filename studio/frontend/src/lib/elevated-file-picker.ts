// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// WebView2's file chooser is unreliable as administrator (#24233, MicrosoftEdge/WebView2Feedback#802).

export interface PickedFile {
  token: string;
  name: string;
  mimeType: string;
  lastModifiedMs: number;
  relativePath: string | null;
  error: string | null;
}

export interface NativeFilePickerBackend {
  pick(request: { multiple: boolean; directory: boolean }): Promise<
    PickedFile[] | null
  >;
  read(token: string): Promise<ArrayBuffer>;
  reportError(message: string): void;
}

type PageWindow = Window & typeof globalThis;

/** Routes every file input in `win` through `backend`. Returns an uninstaller. */
export function installNativeFilePicker(
  win: PageWindow,
  backend: NativeFilePickerBackend,
): () => void {
  const proto = win.HTMLInputElement.prototype;
  const { click, showPicker } = proto;
  const isFileInput = (target: unknown): target is HTMLInputElement =>
    target instanceof win.HTMLInputElement && target.type === "file";
  let busy = false;

  async function pickInto(input: HTMLInputElement): Promise<void> {
    if (busy || input.disabled) {
      return;
    }
    busy = true;
    try {
      const picked = await backend.pick({
        multiple: input.multiple,
        directory: input.webkitdirectory,
      });
      if (!picked?.length) {
        input.dispatchEvent(new Event("cancel", { bubbles: true }));
        return;
      }
      // A file that cannot be read (too large, changed) is reported and skipped, like a browser
      // keeping the rest of a folder; the picker's own filter still runs on what arrives.
      const transfer = new DataTransfer();
      const kept: PickedFile[] = [];
      const failures: string[] = [];
      for (const file of picked) {
        if (file.error) {
          failures.push(file.error);
          continue;
        }
        try {
          const bytes = await backend.read(file.token);
          transfer.items.add(
            new File([bytes], file.name, {
              type: file.mimeType,
              lastModified: file.lastModifiedMs,
            }),
          );
          kept.push(file);
        } catch (error) {
          failures.push(error instanceof Error ? error.message : String(error));
        }
      }
      if (failures.length > 0) {
        backend.reportError(
          failures.length === 1
            ? failures[0]
            : `${failures[0]} (+${failures.length - 1} more)`,
        );
      }
      if (kept.length === 0) {
        input.dispatchEvent(new Event("cancel", { bubbles: true }));
        return;
      }
      input.files = transfer.files;
      // FileList hands back its own File objects, so the folder path is set on those.
      kept.forEach((file, index) => {
        const held = input.files?.[index];
        if (file.relativePath && held) {
          Object.defineProperty(held, "webkitRelativePath", {
            value: file.relativePath,
          });
        }
      });
      input.dispatchEvent(
        new Event("input", { bubbles: true, composed: true }),
      );
      input.dispatchEvent(new Event("change", { bubbles: true }));
    } catch (error) {
      backend.reportError(
        error instanceof Error ? error.message : String(error),
      );
      input.dispatchEvent(new Event("cancel", { bubbles: true }));
    } finally {
      busy = false;
    }
  }

  proto.click = function (this: HTMLInputElement) {
    if (isFileInput(this)) {
      void pickInto(this);
    } else {
      click.call(this);
    }
  };
  proto.showPicker = function (this: HTMLInputElement) {
    if (isFileInput(this)) {
      void pickInto(this);
    } else {
      showPicker.call(this);
    }
  };
  // Real clicks, keyboard activation and <label> clicks skip the patched click(); catch them here.
  const onClick = (event: MouseEvent) => {
    if (isFileInput(event.target)) {
      event.preventDefault();
      void pickInto(event.target);
    }
  };
  win.document.addEventListener("click", onClick, true);
  return () => {
    Object.assign(proto, { click, showPicker });
    win.document.removeEventListener("click", onClick, true);
  };
}

/** Desktop on Windows: installs the native picker when the app runs elevated. */
export async function installElevatedFilePicker(
  win: PageWindow,
): Promise<void> {
  const { invoke } = await import("@tauri-apps/api/core");
  // An older desktop shell has no such command and keeps WebView2's chooser.
  const elevated = await invoke<boolean>("desktop_file_picker_elevated").catch(
    () => false,
  );
  if (!elevated) {
    return;
  }
  const { toast } = await import("./toast");
  installNativeFilePicker(win, {
    pick: (request) =>
      invoke<PickedFile[] | null>("pick_elevated_files", { request }),
    read: (token) => invoke<ArrayBuffer>("read_elevated_file", { token }),
    reportError: (message) => toast.error(message),
  });
}
