// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { folderName } from "../src/features/chat/lib/folder-path.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function hookRunner() {
  const cells: unknown[] = [];
  let at = 0;
  const react = {
    useState: (initial: unknown) => {
      const cell = at++;
      if (!(cell in cells)) cells[cell] = initial;
      return [cells[cell], (value: unknown) => (cells[cell] = value)];
    },
    useEffect: (effect: () => unknown, deps: unknown[]) => {
      const cell = at++;
      const before = cells[cell] as unknown[] | undefined;
      if (before && deps.every((dep, i) => dep === before[i])) return;
      cells[cell] = deps;
      effect();
    },
  };
  return {
    react,
    render: <T>(hook: () => T): T => {
      at = 0;
      return hook();
    },
  };
}

function desktopPick(options: {
  tauri?: boolean;
  owner?: boolean;
  leases: { supported: boolean; byPath: boolean };
  picked?: string | null;
}) {
  const signed = async () => ({ token: "lease", displayName: "repo" });
  const { useDesktopFolderPick } = loadWithStubs<{
    useDesktopFolderPick: () => (() => Promise<unknown>) | null;
  }>(new URL("../src/features/chat/hooks/use-desktop-folder-pick.ts", import.meta.url), {
    "@/features/auth": { useIsAccountOwner: () => options.owner ?? true },
    "@/features/native-intents": {
      pickNativeDocumentFolder: signed,
      pickNativeWorkingFolder: async () => options.picked ?? null,
      useNativePathLeases: () => options.leases,
    },
    "@/lib/api-base": { isTauri: options.tauri ?? true },
    "../lib/folder-path": { folderName },
  });
  return { pick: hookRunner().render(useDesktopFolderPick), signed };
}

test("an attached Desktop sends the folder the OS dialog picked as a path", async () => {
  const leases = { supported: false, byPath: true };
  const { pick } = desktopPick({ leases, picked: "/home/me/repo" });
  assert.deepEqual(await pick?.(), { serverPath: "/home/me/repo", displayName: "repo" });
  const cancelled = desktopPick({ leases, picked: null });
  assert.equal(await cancelled.pick?.(), null);
});

test("Desktop keeps signed grants for a backend it started", () => {
  const { pick, signed } = desktopPick({ leases: { supported: true, byPath: false } });
  assert.equal(pick, signed);
});

test("no folder can be picked before the backend answers, or by another account", () => {
  const byPath = { supported: false, byPath: true };
  assert.equal(desktopPick({ leases: { supported: false, byPath: false } }).pick, null);
  assert.equal(desktopPick({ leases: byPath, owner: false }).pick, null);
  assert.equal(desktopPick({ leases: byPath, tauri: false }).pick, null);
});

async function readiness(health: unknown, usable = false) {
  const { react, render } = hookRunner();
  const real = { fetch: globalThis.fetch, setTimeout: globalThis.setTimeout };
  const timers: Array<() => void> = [];
  Object.assign(globalThis, {
    fetch: async () => ({
      json: async () => {
        if (health instanceof Error) throw health;
        return health;
      },
    }),
    setTimeout: (run: () => void) => timers.push(run),
  });
  try {
    const { useNativePathLeases } = loadWithStubs<{ useNativePathLeases: () => object }>(
      new URL("../src/features/native-intents/use-native-readiness.ts", import.meta.url),
      {
        react,
        "@/lib/api-base": { isTauri: true, apiUrl: (path: string) => path, getApiPort: () => 8888 },
        "@tauri-apps/api/core": { invoke: async () => usable },
      },
    );
    render(useNativePathLeases);
    timers.shift()?.();
    await new Promise((resolve) => real.setTimeout(resolve, 5));
    return render(useNativePathLeases);
  } finally {
    Object.assign(globalThis, real);
  }
}

test("a path is used only once the backend answers that it takes one and cannot check grants", async () => {
  const none = { supported: false, byPath: false };
  const byPath = { supported: false, byPath: true };
  const paths = { project_folder_paths_supported: true };
  assert.deepEqual(await readiness({ native_path_leases_supported: false, ...paths }), byPath);
  assert.deepEqual(await readiness({ native_path_leases_supported: true, ...paths }, false), byPath);
  assert.deepEqual(await readiness({ native_path_leases_supported: true, ...paths }, true), {
    supported: true,
    byPath: false,
  });
  const attached = { native_path_leases_supported: false, desktop_path_key_supported: true };
  assert.deepEqual(await readiness({ ...attached, ...paths }, true), {
    supported: true,
    byPath: false,
  });
  assert.deepEqual(await readiness({ ...attached, ...paths }, false), byPath);
  // A server from before paths were taken at create would leave a refused project behind.
  assert.deepEqual(await readiness({ native_path_leases_supported: false }), none);
  assert.deepEqual(await readiness({ native_path_leases_supported: true }, false), none);
  assert.deepEqual(await readiness(new Error("starting")), none);
  assert.deepEqual(await readiness({ detail: "starting" }), none);
});
