// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

const src = await readSrcAsync("hooks/use-tauri-backend.ts");
const found = /const approveElevation = useCallback\(async \(\) => \{[\s\S]*?\n {2}\}, \[elevationPackages\]\);/.exec(src);
assert.ok(found, "could not find approveElevation");
const body = found[0].replace(
  'await import("@tauri-apps/api/core")',
  "await core()",
);

function harness(install: () => Promise<void>) {
  const calls = { packages: 0, install: 0, errors: [] as string[] };
  const noop = () => {};
  const scope: Record<string, unknown> = {
    useCallback: (fn: unknown) => fn,
    core: async () => ({
      invoke: async (command: string) => {
        assert.equal(command, "install_system_packages");
        calls.packages += 1;
        await install();
      },
    }),
    approvingElevationRef: { current: false },
    elevationResumeRef: { current: "install" },
    elevationPackages: ["cmake"],
    setCurrentStepIndex: noop,
    setProgressDetail: noop,
    setBackendError: (message: string) => calls.errors.push(message),
    startRepair: async () => {},
    startInstall: async () => {
      calls.install += 1;
    },
    forcedRepairRef: { current: false },
    fullInstallRef: { current: false },
    repairReasonRef: { current: null },
  };
  const keys = Object.keys(scope);
  const approve = new Function(
    ...keys,
    body.replace(/^const approveElevation = /, "return "),
  )(...keys.map((key) => scope[key])) as () => Promise<void>;
  return { approve, calls };
}

test("a second click on Allow while the packages install does nothing", async () => {
  let finish = () => {};
  const { approve, calls } = harness(
    () => new Promise((resolve) => (finish = resolve)),
  );
  const first = approve();
  await new Promise((resolve) => setImmediate(resolve));
  await approve();
  finish();
  await first;
  assert.deepEqual(calls, { packages: 1, install: 1, errors: [] });
});

test("a refused password leaves Allow working", async () => {
  const { approve, calls } = harness(() => Promise.reject(new Error("no")));
  await approve();
  await approve();
  assert.deepEqual(calls, {
    packages: 2,
    install: 0,
    errors: ["Error: no", "Error: no"],
  });
});
