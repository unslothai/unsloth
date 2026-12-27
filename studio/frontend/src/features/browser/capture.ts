// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { apiUrl, isTauri } from "@/lib/api-base";
import { callNative } from "./native-support";
import { cropTargets } from "./screenshot-support";
import { hasNativeView, whenNativeViewShown } from "./native-view";
import { requestFrameSnapshot } from "./page-frame";
import { type BrowserTab, currentEntry } from "./store";

const PRINT_TIMEOUT_MS = 20_000;

const isMac = typeof navigator !== "undefined" && /Mac/.test(navigator.platform);

function nativePageOf(tab: BrowserTab): boolean {
  return currentEntry(tab).kind === "web" && hasNativeView(tab.id);
}

/** The desktop app's macOS webview drops print() from frames. */
export function canPrintFrames(): boolean {
  return !(isTauri && isMac);
}

export async function printPage(tab: BrowserTab): Promise<boolean> {
  if (!nativePageOf(tab)) return printFramePage(tab.id);
  await whenNativeViewShown(tab.id);
  return callNative("browser_view_print", { tabId: tab.id }).then(
    () => true,
    () => false,
  );
}

// The page's sandbox can't print, so a copy prints from a frame that can.
export async function printFramePage(tabId: string): Promise<boolean> {
  const html = await requestFrameSnapshot(tabId);
  if (!html) return false;
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts allow-modals");
  frame.setAttribute("aria-hidden", "true");
  frame.tabIndex = -1;
  // A frame with no size may never lay out its images.
  frame.style.cssText = "position:fixed;right:0;bottom:0;width:1px;height:1px;border:0;opacity:0;pointer-events:none";
  frame.src = apiUrl("/api/browser/print");
  return new Promise((resolve) => {
    let finished = false;
    const finish = (printed: boolean) => {
      if (finished) return;
      finished = true;
      window.removeEventListener("message", listener);
      clearTimeout(timer);
      setTimeout(() => frame.remove(), 1000);
      resolve(printed);
    };
    const listener = (event: MessageEvent) => {
      if (event.source !== frame.contentWindow || event.data?.source !== "unsloth-print") return;
      if (event.data.type === "ready") {
        clearTimeout(timer);
        frame.contentWindow?.postMessage({ type: "unsloth:browser-print", html }, "*");
      } else if (event.data.type === "printed") finish(true);
    };
    // Times out only the copy's arrival, not the print dialog.
    const timer = setTimeout(() => finish(false), PRINT_TIMEOUT_MS);
    window.addEventListener("message", listener);
    document.body.appendChild(frame);
  });
}

type CroppableTrack = MediaStreamTrack & { cropTo: (target: unknown) => Promise<void> };

export class OtherSurfaceError extends Error {}

export async function screenshotPage(tab: BrowserTab, element: HTMLElement): Promise<Blob | null> {
  if (isTauri) return nativeScreenshot(tab, element);
  return regionScreenshot(element);
}

const png = (bytes: ArrayBuffer) => (bytes.byteLength > 0 ? new Blob([bytes], { type: "image/png" }) : null);

export async function captureHiddenPage(tab: BrowserTab): Promise<Blob | null> {
  if (!nativePageOf(tab)) return null;
  return png(await callNative<ArrayBuffer>("browser_capture", { tabId: tab.id }));
}

async function nativeScreenshot(tab: BrowserTab, element: HTMLElement): Promise<Blob | null> {
  if (nativePageOf(tab)) {
    // A native view hides under the menu: capture it once it's back.
    if (!(await whenNativeViewShown(tab.id))) return null;
    return png(await callNative<ArrayBuffer>("browser_capture", { tabId: tab.id }));
  }
  await clearOfOverlays(element);
  return withChromeHidden(async () => {
    const rect = element.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return null;
    return png(
      await callNative<ArrayBuffer>("browser_capture", {
        bounds: {
          x: rect.left,
          y: rect.top,
          width: rect.width,
          height: rect.height,
          // innerWidth is rounded down, which can push the crop past the window.
          viewportWidth: window.visualViewport?.width ?? window.innerWidth,
        },
      }),
    );
  });
}

async function regionScreenshot(element: HTMLElement): Promise<Blob | null> {
  const crop = cropTargets();
  if (!crop) return null;
  const target = await crop.fromElement(element);
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: { displaySurface: "browser", frameRate: 30 },
    audio: false,
    preferCurrentTab: true,
    selfBrowserSurface: "include",
    surfaceSwitching: "exclude",
    monitorTypeSurfaces: "exclude",
  } as DisplayMediaStreamOptions);
  const video = document.createElement("video");
  try {
    const [track] = stream.getVideoTracks();
    if (!track) return null;
    try {
      await (track as CroppableTrack).cropTo(target);
    } catch {
      throw new OtherSurfaceError();
    }
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    await clearOfOverlays(element);
    return await withChromeHidden(async () => {
      if (!(await steadyFrames(video, track, element))) return null;
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d")?.drawImage(video, 0, 0);
      return await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
    });
  } finally {
    video.srcObject = null;
    for (const track of stream.getTracks()) track.stop();
  }
}

function nextFrame(video: HTMLVideoElement): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, 250);
    const done = () => {
      clearTimeout(timer);
      resolve();
    };
    if (typeof video.requestVideoFrameCallback === "function") video.requestVideoFrameCallback(done);
    else requestAnimationFrame(done);
  });
}

const STEADY_MIN_MS = 250;
const STEADY_MAX_MS = 2000;
const STEADY_FRAMES = 3;

async function steadyFrames(video: HTMLVideoElement, track: MediaStreamTrack, element: HTMLElement): Promise<boolean> {
  const started = performance.now();
  let last = "";
  let same = 0;
  while (performance.now() - started < STEADY_MAX_MS) {
    await nextFrame(video);
    if (track.readyState === "ended") return false;
    const rect = element.getBoundingClientRect();
    const size = `${video.videoWidth}x${video.videoHeight}/${Math.round(rect.width)}x${Math.round(rect.height)}`;
    same = size === last && video.videoWidth > 0 ? same + 1 : 0;
    last = size;
    if (same >= STEADY_FRAMES && performance.now() - started >= STEADY_MIN_MS) break;
  }
  return track.readyState !== "ended" && video.videoWidth > 0;
}

const UNPAINTED_MS = 1000;

const OVERLAY_SELECTOR = '[data-radix-popper-content-wrapper], [role="dialog"], [role="alertdialog"], [role="menu"]';

function intersects(a: DOMRect, b: DOMRect): boolean {
  return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
}

/** The next frame. A minimised or tray window gets none, so there it is over at once. */
function painted(): Promise<void> {
  return new Promise((resolve) => {
    if (document.hidden) {
      resolve();
      return;
    }
    // The window can be hidden while it waits.
    const timer = setTimeout(resolve, UNPAINTED_MS);
    requestAnimationFrame(() => {
      clearTimeout(timer);
      resolve();
    });
  });
}

async function clearOfOverlays(element: HTMLElement, timeoutMs = 1000): Promise<void> {
  const started = performance.now();
  while (!document.hidden && performance.now() - started < timeoutMs) {
    const rect = element.getBoundingClientRect();
    const covered = [...document.querySelectorAll<HTMLElement>(OVERLAY_SELECTOR)].some((overlay) => {
      if (element.contains(overlay)) return false;
      const box = overlay.getBoundingClientRect();
      return box.width > 0 && box.height > 0 && intersects(box, rect);
    });
    if (!covered) break;
    await painted();
  }
  await painted();
  await painted();
}

const CAPTURE_STYLE =
  "[data-sonner-toaster],[role=tooltip],[data-radix-popper-content-wrapper]:has([role=tooltip]),.browser-file-toolbar,[data-annotate-chrome]{visibility:hidden!important}";

async function withChromeHidden<T>(capture: () => Promise<T>): Promise<T> {
  const style = document.createElement("style");
  style.textContent = CAPTURE_STYLE;
  document.head.appendChild(style);
  try {
    await painted();
    await painted();
    return await capture();
  } finally {
    style.remove();
  }
}
