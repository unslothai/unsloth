// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

const RELEASE = "https://github.com/unslothai/unsloth/releases/tag/v0.1.941-beta";
// What the opener plugin reports in a distrobox, where xdg-open finds no display.
const XDG_OPEN_EXIT_3 = `Launcher "xdg-open" "${RELEASE}" failed with ExitStatus(unix_wait_status(768))`;

type Invoked = { command: string; args: unknown };

function setPlatform(platform: string): void {
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { platform, userAgent: `Mozilla/5.0 (${platform}) AppleWebKit/605.1.15` },
  });
}

function openLinkWith(opener: "opens" | "fails", portal: "opens" | "fails", platform = "Linux x86_64") {
  setPlatform(platform);
  const opened: string[] = [];
  const invoked: Invoked[] = [];
  const mod = loadWithStubs<{
    openExternalLink: (url: string) => void;
    openExternalUrl: (url: string) => Promise<void>;
  }>(new URL("../src/lib/open-link.ts", import.meta.url), {
    "@/lib/api-base": { isTauri: true },
    "@tauri-apps/plugin-opener": {
      openUrl: async (url: string) => {
        if (opener === "fails") throw XDG_OPEN_EXIT_3;
        opened.push(url);
      },
    },
    "@tauri-apps/api/core": {
      invoke: async (command: string, args: unknown) => {
        invoked.push({ command, args });
        if (portal === "fails") throw "Desktop portal: org.freedesktop.portal.Desktop was not provided";
      },
    },
  });
  return { ...mod, opened, invoked };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

test("a link xdg-open cannot open goes to the desktop portal", async () => {
  const link = openLinkWith("fails", "opens");
  const errors: unknown[] = [];
  const consoleError = console.error;
  console.error = (...args: unknown[]) => errors.push(args);
  try {
    link.openExternalLink(RELEASE);
    for (let i = 0; i < 5; i++) await settle();
  } finally {
    console.error = consoleError;
  }
  assert.deepEqual(link.invoked, [{ command: "open_url_portal", args: { url: RELEASE } }]);
  assert.deepEqual(errors, []);
});

test("the portal is not asked when the opener worked", async () => {
  const link = openLinkWith("opens", "opens");
  await link.openExternalUrl(RELEASE);
  assert.deepEqual(link.opened, [RELEASE]);
  assert.deepEqual(link.invoked, []);
});

test("when both fail, the caller gets both reasons", async () => {
  const link = openLinkWith("fails", "fails");
  await assert.rejects(link.openExternalUrl(RELEASE), (error: Error) => {
    assert.match(error.message, /unix_wait_status\(768\)/);
    assert.match(error.message, /Desktop portal/);
    return true;
  });
});

test("macOS and Windows never reach the Linux-only portal", async () => {
  for (const platform of ["MacIntel", "Win32"]) {
    const link = openLinkWith("fails", "opens", platform);
    await assert.rejects(link.openExternalUrl(RELEASE), /unix_wait_status\(768\)/);
    assert.deepEqual(link.invoked, [], platform);
  }
});

test("non-web schemes are refused before any launcher runs", async () => {
  const link = openLinkWith("opens", "opens");
  await assert.rejects(link.openExternalUrl("file:///etc/passwd"));
  assert.deepEqual(link.opened, []);
  assert.deepEqual(link.invoked, []);
});

test("a release page that cannot open leaves a toast with its link and a Copy action", async () => {
  const toasts: Array<{ kind: string; title: string; options?: Record<string, unknown> }> = [];
  const dismissed: unknown[] = [];
  const copied: string[] = [];
  const toast = {
    error: (title: string, options?: Record<string, unknown>) => {
      toasts.push({ kind: "error", title, options });
      return "failure-toast";
    },
    success: (title: string) => toasts.push({ kind: "success", title }),
    dismiss: (id: unknown) => dismissed.push(id),
  };
  const { openReleasePage } = loadWithStubs<{
    openReleasePage: (url: string) => Promise<string | null>;
  }>(new URL("../src/hooks/use-tauri-update.ts", import.meta.url), {
    react: { useEffect() {}, useRef() {}, useState() {} },
    "@/lib/api-base": { isTauri: true },
    "@/lib/copy-to-clipboard": {
      copyToClipboard: async (text: string) => {
        copied.push(text);
        return true;
      },
    },
    "@/lib/desktop-update-activity": { engineUpdateInFlight: () => false },
    "@/lib/desktop-update-progress": { BACKEND_NOT_STARTED: {}, advanceBackend: () => ({}) },
    "@/lib/tauri-diagnostics": { copySupportDiagnostics: async () => ({ copied: true }) },
    "@/lib/tauri-updater": {},
    "@/lib/open-link": {
      openExternalUrl: async () => {
        throw new Error(XDG_OPEN_EXIT_3);
      },
    },
    "@/lib/toast": { toast },
  });

  const failure = await openReleasePage(RELEASE);
  assert.match(failure ?? "", /unix_wait_status\(768\)/);
  assert.equal(toasts.length, 1);
  const { options } = toasts[0];
  assert.equal(toasts[0].title, "Could not open release page");
  assert.ok(String(options?.description).includes(RELEASE), "the toast shows the link");
  assert.equal(options?.duration, Infinity);
  const action = options?.action as { label: string; onClick: (event: { preventDefault(): void }) => void };
  assert.equal(action.label, "Copy link");

  let prevented = false;
  action.onClick({ preventDefault: () => (prevented = true) });
  await settle();
  assert.ok(prevented, "the toast stays up until the copy lands");
  assert.deepEqual(copied, [RELEASE]);
  assert.deepEqual(dismissed, ["failure-toast"]);
  assert.equal(toasts.at(-1)?.title, "Release page link copied");
});
