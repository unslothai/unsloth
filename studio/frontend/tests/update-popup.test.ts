// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import * as downloadLine from "../src/components/tauri/backend-download-progress.ts";
import type * as Popup from "../src/components/tauri/update-popup.tsx";
import type * as Context from "../src/hooks/tauri-update-context.ts";
import type { TauriUpdateController } from "../src/hooks/use-tauri-update.ts";
import type * as Progress from "../src/lib/desktop-update-progress.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const src = (path: string) => new URL(`../src/${path}`, import.meta.url);

const progress = loadWithStubs<typeof Progress>(
  src("lib/desktop-update-progress.ts"),
  {
    "@/components/tauri/backend-download-progress": downloadLine,
  },
);
const { desktopUpdatePercent } = progress;

// Printed by an update of 2026.12.14 to 2026.12.15 on a Mac, in this order.
const REAL_UPDATE = [
  "",
  "  🦥 Unsloth Studio Setup",
  "  frontend       bundled (Tauri)",
  "  node           v24.14.0 | npm 11.9.0 (system)",
  "                 unsloth 2026.12.14 -> 2026.12.15 available, updating...",
  "  deps           [=-------------------]  1/18  pip bootstrap (satisfied, skipped)",
  "  deps           [==========----------]  9/18  anyio check         ",
  "  deps           [====================] 18/18  finalizing          ",
  "  setup          the update changed setup or its Node pin; finishing with the new version",
  "  🦥 Unsloth Studio Setup",
  "  node           v24.14.0 | npm 11.9.0 (system)",
  "  python         dependencies up to date",
  "  transformers   5.15.1 sidecar current",
  "  gpu            Apple Silicon (Metal, unified memory)",
  "Downloading llama.cpp-source.tar.gz:  49.7% (8.0 MiB/16.1 MiB) at 2.6 MiB/s",
  "Downloading llama.cpp-source.tar.gz: 100.0% (16.1 MiB/16.1 MiB) at 2.5 MiB/s",
  "Downloading llama-bin-macos-arm64.tar.gz:   8.6% (1.0 MiB/11.7 MiB) at 2.6 MiB/s",
  "  llama.cpp      prebuilt installed and validated",
  "  whisper.cpp    prebuilt installed",
  "Downloading audio-metal.tar.gz:  51.7% (16.0 MiB/31.0 MiB) at 2.3 MiB/s",
  "  audio.cpp      prebuilt installed",
  "  Unsloth Studio Installed",
];

test("one bar covers the whole update and never moves back", () => {
  const seen = REAL_UPDATE.map((_, i) =>
    desktopUpdatePercent("updating-backend", REAL_UPDATE.slice(0, i + 1), 0),
  );
  for (const downloaded of [0, 40, 100]) {
    seen.push(desktopUpdatePercent("downloading", REAL_UPDATE, downloaded));
  }
  seen.push(desktopUpdatePercent("installing", REAL_UPDATE, 100));
  for (let i = 1; i < seen.length; i++) {
    assert.ok(
      seen[i] >= seen[i - 1],
      `${seen[i - 1]} -> ${seen[i]} at ${REAL_UPDATE[i]}`,
    );
  }
  assert.ok(new Set(seen).size >= 12, `the bar hardly moves: ${seen}`);
  assert.ok(seen[0] > 0 && (seen.at(-1) ?? 0) < 100);
});

test("a file download fills only its own stage", () => {
  const at = (line: string) =>
    desktopUpdatePercent(
      "updating-backend",
      ["  transformers   5.15.1 sidecar current", line],
      0,
    );
  const start = at("");
  const half = at("Downloading llama.tar.gz: 50.0% (5 MiB/10 MiB) at 1 MiB/s");
  const whole = at(
    "Downloading llama.tar.gz: 100.0% (10 MiB/10 MiB) at 1 MiB/s",
  );
  assert.ok(start < half && half < whole);
  assert.equal(whole, at("  llama.cpp      prebuilt installed and validated"));
  assert.equal(
    at("Downloading whisper.tar.gz: 25.0 MiB downloaded at 2.0 MiB/s"),
    start,
  );
});

test("several counts on one line read as the last, and odd output moves nothing", () => {
  const one = (line: string) =>
    desktopUpdatePercent("updating-backend", [line], 0);
  const joined =
    "  deps           [=---]  1/18  pip bootstrap  deps           [====] 18/18  finalizing";
  assert.equal(one(joined), one("  deps           [====] 18/18  finalizing"));
  for (const line of [
    "deps",
    "  deps  broken",
    "  gpu            NVIDIA",
    "installing 5/5 things",
  ]) {
    assert.equal(one(line), one(""), line);
  }
});

const pass = ({ children }: React.PropsWithChildren) =>
  React.createElement(React.Fragment, null, children);
const { UpdatePopup } = loadWithStubs<typeof Popup>(
  src("components/tauri/update-popup.tsx"),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/components/tauri/diagnostics-copy-actions": {
      DiagnosticsCopyActions: pass,
    },
    "@/components/ui/alert-dialog": {
      AlertDialog: pass,
      AlertDialogContent: pass,
      AlertDialogDescription: pass,
      AlertDialogTitle: pass,
    },
    "@/components/ui/button": { Button: pass },
    "@/components/ui/progress": {
      Progress: ({ value }: { value: number }) => `BAR=${value};`,
    },
    "@/i18n": { useT: () => (key: string) => `${key} ` },
    "@/lib/desktop-update-progress": progress,
    "@/lib/utils": { cn: () => "" },
    "@/lib/chevron-icons": {},
    "@hugeicons/react": { HugeiconsIcon: () => null },
  },
);

function render(over: Partial<React.ComponentProps<typeof UpdatePopup>>) {
  const html = renderToStaticMarkup(
    React.createElement(UpdatePopup, {
      status: "downloading",
      logs: REAL_UPDATE,
      progress: 40,
      error: null,
      onRetry() {},
      onSkipRestart() {},
      onCopyDiagnostics: async () => ({
        ok: true,
        report: "",
        source: "tauri" as const,
      }),
      ...over,
    }),
  );
  return html.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ");
}

test("while updating: a title, what happens next, one bar with its number, and no log", () => {
  for (const status of [
    "updating-backend",
    "downloading",
    "installing",
  ] as const) {
    const html = render({ status });
    const percent = desktopUpdatePercent(status, REAL_UPDATE, 40);
    assert.match(
      html,
      new RegExp(
        `desktopUpdate\\.installing ${percent}% desktopUpdate\\.restartWhenDone BAR=${percent};`,
      ),
    );
    assert.doesNotMatch(html, /showUpdate|desktopStartup\.retry/);
  }
});

test("a failure says why and offers a way out instead of the bar", () => {
  const html = render({ status: "error", error: "disk full" });
  assert.match(html, /desktopUpdate\.failed disk full/);
  assert.match(
    html,
    /details\.showUpdate desktopUpdate\.skipRestart desktopStartup\.retry/,
  );
  assert.doesNotMatch(html, /BAR=/);
});

test("the log and Copy Diagnostics open together, even with nothing logged", () => {
  const popup = readSrc("components/tauri/update-popup.tsx");
  assert.match(
    popup,
    /\{detailsOpen && \([\s\S]*\{logs\.length > 0 && \([\s\S]*<\/pre>\s*\)\}\s*<DiagnosticsCopyActions/,
  );
});

test("the popup cannot be dismissed, and keeps keys from the app behind it", () => {
  const popup = readSrc("components/tauri/update-popup.tsx");
  assert.match(popup, /<AlertDialog open=\{true\}>/);
  assert.match(
    popup,
    /onEscapeKeyDown=\{\(event\) => event\.preventDefault\(\)\}/,
  );
  assert.match(
    popup,
    /if \(event\.key !== "F11"\) event\.stopPropagation\(\);/,
  );
  assert.match(
    popup,
    /event\.stopImmediatePropagation\(\);\s*popup\.current\?\.focus\(\);/,
  );
});

test("the app stays in view during an update, without Settings or an image over it", () => {
  const provider = readSrc("app/provider.tsx");
  const layer = provider.slice(
    provider.indexOf("function TauriUpdateLayer("),
    provider.indexOf("const HIDDEN_TITLEBAR_SIDEBAR_ROUTES"),
  );
  assert.match(layer, /const content = isUpdating \? \(\s*<UpdatePopup/);
  assert.match(layer, /\{content\}\s*\{appContent\}/);
  assert.match(
    layer,
    /if \(!isUpdating\) return;\s*setUpdatePopupOpen\(true\);\s*useSettingsDialogStore\.getState\(\)\.closeDialog\(\);\s*useImageViewerStore\.getState\(\)\.close\(\);/,
  );
  assert.match(
    provider,
    /const showSidebarSurface = showApp && !hidesTitlebarSidebar;/,
  );
});

function shown(
  over: Partial<TauriUpdateController>,
  {
    due = true,
    frequency = "always",
  }: { due?: boolean; frequency?: string } = {},
) {
  const { useDesktopUpdate } = loadWithStubs<typeof Context>(
    src("hooks/tauri-update-context.ts"),
    {
      react: React,
      "@/hooks/use-notification-frequency": {
        useNotificationFrequency: () => frequency,
        useNotificationGate: (_channel: string, wanted: boolean) =>
          wanted && due && frequency !== "off",
      },
    },
  );
  const { cardOpen, cardClosed, updating } = useDesktopUpdate({
    status: "available",
    info: { version: "2", currentVersion: "1" },
    dismissed: false,
    reopened: false,
    lastFailure: null,
    ...over,
  } as TauriUpdateController);
  return [
    cardOpen && "card",
    cardClosed && "button",
    updating && "updating",
  ].filter(Boolean);
}

test("an update shows as its card, or once that is closed as the sidebar button, never both", () => {
  assert.deepEqual(shown({}), ["card"]);
  assert.deepEqual(shown({ dismissed: true }), ["button"]);
  assert.deepEqual(shown({}, { due: false }), ["button"], "not due a reminder");
  assert.deepEqual(
    shown({ reopened: true }, { due: false }),
    ["card"],
    "asked for",
  );
  assert.deepEqual(shown({ dismissed: true, status: "checking" }), ["button"]);
  assert.deepEqual(
    shown({ status: "checking" }),
    [],
    "the card is only away for a moment",
  );
  assert.deepEqual(shown({ status: "downloading" }), ["updating"]);
  assert.deepEqual(shown({ info: null, status: "idle" }), []);
  assert.deepEqual(
    shown({ dismissed: true }, { frequency: "off" }),
    [],
    "reminders are off",
  );
});

test("a failed update stays reachable after its card is closed", () => {
  const lastFailure = {
    error: "x",
    phase: "backend",
    progress: 0,
    logs: [],
  } as const;
  assert.deepEqual(
    shown({ status: "idle", lastFailure: { ...lastFailure, logs: [] } }),
    ["card"],
  );
  assert.deepEqual(
    shown({
      status: "idle",
      dismissed: true,
      lastFailure: { ...lastFailure, logs: [] },
    }),
    ["button"],
  );
});

test("the sidebar button brings the card back, or opens the update section on the web", () => {
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.match(
    sidebar,
    /if \(desktopUpdate\) \{\s*desktopUpdate\.reopen\(\);\s*\} else \{[\s\S]{0,120}openDialog\("about", \{ scrollTarget: "about-updates" \}\)/,
  );
  assert.equal(
    sidebar.match(/<SidebarUpdateButton/g)?.length,
    2,
    "beside the cog, and in the rail",
  );
});

test("the web keeps the button back until its card is gone", () => {
  const banner = readSrc("components/web/update-banner.tsx");
  assert.match(
    banner,
    /offer: status \?\? current\.offer,\s*cardOpen: status != null && open,/,
  );
  assert.match(
    readSrc("components/app-sidebar.tsx"),
    /useWebUpdateOffer\(\(s\) => \(s\.cardOpen \? null : s\.offer\)\)/,
  );
});

test("the macOS menu bar cannot open anything behind the popup", () => {
  assert.match(
    readSrc("app/provider.tsx"),
    /setUpdatePopupOpen\(true\);[\s\S]{0,200}return \(\) => setUpdatePopupOpen\(false\);\s*\}, \[isUpdating\]\);/,
  );
  assert.match(
    readSrc("app/routes/__root.tsx"),
    /\}, desktopShellReady && !updatePopupOpen\);/,
  );
});
