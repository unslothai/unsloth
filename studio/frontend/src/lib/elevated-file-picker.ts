// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// WebView2 cannot reliably open its file chooser when the Windows app runs as administrator
// (#24233, MicrosoftEdge/WebView2Feedback#802). There, every <input type="file"> opens the app's
// own dialog instead and receives the picked files as if the browser had chosen them.

export interface PickRequest {
  extensions: string[];
  multiple: boolean;
  directory: boolean;
}

export interface PickedFile {
  token: string;
  name: string;
  size: number;
  lastModifiedMs: number;
  relativePath: string | null;
}

export interface NativeFilePickerBackend {
  /** null = cancelled. */
  pick(request: PickRequest): Promise<PickedFile[] | null>;
  read(token: string): Promise<ArrayBuffer>;
  release(tokens: string[]): Promise<void>;
  reportError(message: string): void;
}

const MIME_BY_EXTENSION: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  jfif: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  bmp: "image/bmp",
  svg: "image/svg+xml",
  ico: "image/x-icon",
  tif: "image/tiff",
  tiff: "image/tiff",
  avif: "image/avif",
  heic: "image/heic",
  heif: "image/heif",
  mp4: "video/mp4",
  m4v: "video/mp4",
  webm: "video/webm",
  mov: "video/quicktime",
  mkv: "video/x-matroska",
  avi: "video/x-msvideo",
  ogv: "video/ogg",
  "3gp": "video/3gpp",
  mpg: "video/mpeg",
  mpeg: "video/mpeg",
  mp3: "audio/mpeg",
  wav: "audio/wav",
  m4a: "audio/mp4",
  aac: "audio/aac",
  ogg: "audio/ogg",
  oga: "audio/ogg",
  opus: "audio/ogg",
  flac: "audio/flac",
  weba: "audio/webm",
  txt: "text/plain",
  md: "text/markdown",
  csv: "text/csv",
  tsv: "text/tab-separated-values",
  html: "text/html",
  htm: "text/html",
  css: "text/css",
  xml: "text/xml",
  js: "text/javascript",
  mjs: "text/javascript",
  json: "application/json",
  pdf: "application/pdf",
  rtf: "application/rtf",
  zip: "application/zip",
  doc: "application/msword",
  docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  xls: "application/vnd.ms-excel",
  xlsx: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  ppt: "application/vnd.ms-powerpoint",
  pptx: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  odt: "application/vnd.oasis.opendocument.text",
  ods: "application/vnd.oasis.opendocument.spreadsheet",
  odp: "application/vnd.oasis.opendocument.presentation",
};

/** What Chromium would put in File.type; "" when it is not a common type. */
export function mimeForName(name: string): string {
  const dot = name.lastIndexOf(".");
  if (dot < 0) return "";
  return MIME_BY_EXTENSION[name.slice(dot + 1).toLowerCase()] ?? "";
}

/** The dialog's "Supported files" extensions; [] = no filter, only "All files". */
export function acceptToExtensions(accept: string): string[] {
  const out = new Set<string>();
  for (const raw of accept.split(",")) {
    const token = raw.trim().toLowerCase();
    if (!token) continue;
    if (token === "*" || token === "*/*") return [];
    if (token.startsWith(".")) {
      out.add(token.slice(1));
      continue;
    }
    const slash = token.indexOf("/");
    if (slash <= 0) continue;
    const wildcard = token.endsWith("/*") ? token.slice(0, slash + 1) : null;
    for (const [ext, mime] of Object.entries(MIME_BY_EXTENSION)) {
      if (wildcard ? mime.startsWith(wildcard) : mime === token) out.add(ext);
    }
  }
  return [...out];
}

type PageWindow = Window & typeof globalThis;

function isFileInput(
  win: PageWindow,
  target: unknown,
): target is HTMLInputElement {
  return target instanceof win.HTMLInputElement && target.type === "file";
}

/** Routes every file input in `win` through `backend`. Returns an uninstaller. */
export function installNativeFilePicker(
  win: PageWindow,
  backend: NativeFilePickerBackend,
): () => void {
  const proto = win.HTMLInputElement.prototype;
  const nativeClick = proto.click;
  const nativeShowPicker = proto.showPicker;
  let busy = false;

  const cancel = (input: HTMLInputElement) =>
    input.dispatchEvent(new Event("cancel", { bubbles: true }));

  async function pickInto(input: HTMLInputElement): Promise<void> {
    if (busy || input.disabled) return;
    busy = true;
    let pending: string[] = [];
    try {
      const picked = await backend.pick({
        extensions: acceptToExtensions(input.accept),
        multiple: input.multiple,
        directory: input.webkitdirectory,
      });
      if (!picked || picked.length === 0) {
        cancel(input);
        return;
      }
      pending = picked.map((file) => file.token);
      const files: File[] = [];
      for (const file of picked) {
        const bytes = await backend.read(file.token);
        pending = pending.filter((token) => token !== file.token);
        files.push(
          new File([bytes], file.name, {
            type: mimeForName(file.name),
            lastModified: file.lastModifiedMs,
          }),
        );
      }
      const transfer = new DataTransfer();
      for (const file of files) transfer.items.add(file);
      input.files = transfer.files;
      // FileList hands back its own File objects, so the folder path is set on those.
      picked.forEach((file, index) => {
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
      if (pending.length > 0)
        void backend.release(pending).catch(() => undefined);
      backend.reportError(
        error instanceof Error ? error.message : String(error),
      );
      cancel(input);
    } finally {
      busy = false;
    }
  }

  proto.click = function click(this: HTMLInputElement) {
    if (isFileInput(win, this)) {
      void pickInto(this);
      return;
    }
    nativeClick.call(this);
  };
  proto.showPicker = function showPicker(this: HTMLInputElement) {
    if (isFileInput(win, this)) {
      void pickInto(this);
      return;
    }
    nativeShowPicker.call(this);
  };
  // Real clicks, keyboard activation and <label> clicks reach the input as a click event.
  const onClick = (event: MouseEvent) => {
    if (!isFileInput(win, event.target)) return;
    event.preventDefault();
    void pickInto(event.target);
  };
  win.document.addEventListener("click", onClick, true);

  return () => {
    proto.click = nativeClick;
    proto.showPicker = nativeShowPicker;
    win.document.removeEventListener("click", onClick, true);
  };
}

/** Desktop on Windows: installs the native picker when the app runs elevated. */
export async function installElevatedFilePicker(
  win: PageWindow,
): Promise<void> {
  const { invoke } = await import("@tauri-apps/api/core");
  let elevated = false;
  try {
    elevated = await invoke<boolean>("desktop_file_picker_elevated");
  } catch {
    // An older desktop shell without the command keeps WebView2's chooser.
    return;
  }
  if (!elevated) return;
  const { toast } = await import("./toast");
  installNativeFilePicker(win, {
    pick: (request) =>
      invoke<PickedFile[] | null>("pick_elevated_files", { request }),
    read: (token) => invoke<ArrayBuffer>("read_elevated_file", { token }),
    release: (tokens) => invoke<void>("release_elevated_files", { tokens }),
    reportError: (message) => toast.error(message),
  });
}
