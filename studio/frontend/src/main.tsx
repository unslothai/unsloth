// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// First, so every module reads the OS languages (see system-languages.ts).
import "./i18n/system-languages";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "./index.css";
import { App } from "./app/app";
import {
  applyCodeBlockContainment,
  watchCodeBlockContainmentOverride,
} from "./components/assistant-ui/code-block-containment";
import {
  applyMathBlockContainment,
  watchMathBlockContainmentOverride,
} from "./components/assistant-ui/math-block-containment";
import {
  applyMessageRowContainment,
  watchMessageRowContainmentOverride,
} from "./components/assistant-ui/message-row-containment";
import {
  applyReasoningRowContainment,
  watchReasoningRowContainmentOverride,
} from "./components/assistant-ui/reasoning-row-containment";
import { watchFormulaCopy } from "./components/assistant-ui/thread-fast-copy";
import { fetchDeviceType } from "./config/env";
import { ORB_WIDGET_QUERY } from "./features/chat/voice/orb-widget";
import { refreshSession } from "./features/auth/api";
import {
  getPostAuthRoute,
  hasAuthToken,
  hasSettledAuthSession,
} from "./features/auth/session";
import { startStartupCredentialBootstrap } from "./features/credentials/bootstrap";
import { loadChatPage, prefetchChatPage } from "./features/chat/load-chat-page";
import { loadGpuRendering } from "./features/settings/api/gpu-rendering";
import {
  applyInterfaceScaleBeforeFirstPaint,
  useInterfaceScaleStore,
} from "./features/settings/stores/interface-scale-store";
import {
  shortcutOwningBinding,
  useKeyboardShortcutsStore,
} from "./features/settings/stores/keyboard-shortcuts-store";
import { syncBrowserThemeColor } from "./features/settings/stores/theme-store";
import { initializeLocale } from "./i18n";
import { isTauri } from "./lib/api-base";
import { markAppSessionStart } from "./lib/app-session-start";
import { watchClosingDialogFocus } from "./lib/closing-dialog-focus";
import { watchDesktopEditHistory } from "./lib/desktop-edit-history";
import { watchDesktopFullscreen } from "./lib/desktop-fullscreen";
import { setHubSessionRefresh } from "./lib/hf-endpoint";
import { watchInputModality } from "./lib/input-modality";
import { watchMacStrayKeyText } from "./lib/mac-stray-key-text";
import { watchModalPointerLock } from "./lib/modal-pointer-lock";
import { watchOverlayScrollbarGutter } from "./lib/overlay-scrollbar";
import { pinPointerListenerRegions } from "./lib/pointer-listener-pin";
import { watchSpellCheck } from "./lib/spellcheck";
import { trustSurfaceRegistry } from "./lib/surface-registry";
import { watchTimeFormat } from "./lib/time-format";

markAppSessionStart();
syncBrowserThemeColor();
setHubSessionRefresh(refreshSession);

const startPath = window.location.pathname;
const chatPageAtStart =
  startPath === "/chat" ||
  (startPath === "/" && hasAuthToken() && getPostAuthRoute() === "/chat")
    ? loadChatPage().then(
        () => undefined,
        () => undefined,
      )
    : null;

const rootElement = document.getElementById("root");
if (!rootElement) {
  throw new Error("Root element not found");
}
// Everything rendered into the root that a shortcut check looks for registers itself.
trustSurfaceRegistry(rootElement);
const root = createRoot(rootElement);

if (isTauri) {
  document.documentElement.classList.add("tauri");
  watchDesktopFullscreen(
    window,
    () =>
      shortcutOwningBinding(
        useKeyboardShortcutsStore.getState().overrides,
        "F11",
      ) !== null,
  );
}

const uaLower = navigator.userAgent.toLowerCase();
if (uaLower.includes("linux") && !uaLower.includes("android")) {
  document.documentElement.classList.add("render-linux");
}

if (isTauri && document.documentElement.classList.contains("render-linux")) {
  watchDesktopEditHistory(
    window,
    document,
    (chord) =>
      shortcutOwningBinding(
        useKeyboardShortcutsStore.getState().overrides,
        chord,
      ) !== null,
  );
}

// WebKitGTK's CPU painter re-blurs CSS shadows on every repaint; index.css flattens the large ones.
// Only on the shell's explicit yes: an older shell without the answer keeps the shadows.
if (isTauri && document.documentElement.classList.contains("render-linux")) {
  loadGpuRendering().then(
    (status) => {
      if (status.cpuPainting) {
        document.documentElement.classList.add("webkit-cpu-paint");
      }
      if (status.legacyCompositor) {
        document.documentElement.classList.add("webkit-legacy-compositor");
      }
      if (status.compositingOff) {
        document.documentElement.classList.add("webkit-no-compositing");
      }
    },
    () => undefined,
  );
}

if (uaLower.includes("windows")) {
  document.documentElement.classList.add("client-windows");
  if (isTauri) {
    void import("./lib/elevated-file-picker")
      .then(({ installElevatedFilePicker }) => installElevatedFilePicker(window))
      .catch(() => undefined);
  }
}

// Must run before the first render: arming the containment rule late relayouts the first thread.
applyMathBlockContainment();
watchMathBlockContainmentOverride();
applyCodeBlockContainment();
watchCodeBlockContainmentOverride();
applyReasoningRowContainment();
watchReasoningRowContainmentOverride();
applyMessageRowContainment();
watchMessageRowContainmentOverride();

watchOverlayScrollbarGutter(window);
watchInputModality(window);
// Before any panel group mounts: their document pointer listeners then never change WebKit's page-wide set.
pinPointerListenerRegions(document);
watchClosingDialogFocus(document);
watchModalPointerLock(document);

watchSpellCheck(window);
watchTimeFormat(window);
watchFormulaCopy(document);

// The macOS app types a control character for a key the page leaves unhandled (#14764).
if (isTauri && /Mac/.test(navigator.platform)) {
  watchMacStrayKeyText(window);
}

const APP_SHELL_READY_EVENT = "unsloth:app-shell-ready";
const CHAT_PREFETCH_FALLBACK_MS = 3000;

const isOrbWidget =
  isTauri && new URLSearchParams(window.location.search).has(ORB_WIDGET_QUERY);
if (isOrbWidget) {
  const transparent = document.createElement("style");
  transparent.textContent = "html, body, #root { background: transparent !important; overflow: hidden; }";
  document.head.appendChild(transparent);
}

function renderApp(): void {
  if (isOrbWidget) {
    void import("./components/assistant-ui/orb-widget-view").then(({ OrbWidgetView }) =>
      root.render(
        <StrictMode>
          <OrbWidgetView />
        </StrictMode>,
      ),
    );
    return;
  }
  root.render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
  if (!chatPageAtStart) {
    const prefetchOnce = () => {
      window.removeEventListener(APP_SHELL_READY_EVENT, afterReady);
      window.clearTimeout(fallback);
      prefetchChatPage();
    };
    const afterReady = () => {
      window.setTimeout(prefetchOnce, 0);
    };
    window.addEventListener(APP_SHELL_READY_EVENT, afterReady, { once: true });
    const fallback = window.setTimeout(prefetchOnce, CHAT_PREFETCH_FALLBACK_MS);
  }
}

// No locale or zoom for the widget: its strings come translated, and a zoom would break CSS px = logical px.
const localeInitialization = isOrbWidget ? "en" : initializeLocale();
const interfaceScaleInitialization = isOrbWidget
  ? Promise.resolve()
  : applyInterfaceScaleBeforeFirstPaint(useInterfaceScaleStore.getState().scale);
if (isOrbWidget) {
  renderApp();
} else if (typeof localeInitialization !== "string" || isTauri || chatPageAtStart) {
  Promise.all([
    localeInitialization,
    interfaceScaleInitialization,
    chatPageAtStart,
  ]).then(renderApp);
} else {
  renderApp();
}

fetchDeviceType().catch(() => undefined);

// Desktop signs in after its backend starts, so its gate owns reconciliation.
if (
  !isTauri &&
  hasSettledAuthSession() &&
  startPath !== "/login" &&
  startPath !== "/change-password"
) {
  startStartupCredentialBootstrap();
}
