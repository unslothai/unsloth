// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import { calls, toast } from "./helpers/toast-stub.mjs";

const COMMAND =
  'uv pip install --python "C:\\Users\\Jo Li\\python.exe" "triton-windows>=3.8,<3.9"';
interface Hint {
  id: string;
  onDismiss: () => void;
  action?: {
    onClick: (event: { preventDefault: () => void }) => Promise<void>;
  };
}
const hint = (at: number) => calls[at]?.options as unknown as Hint;
let copied: string[] = [];
let copyWorks = true;

function page() {
  calls.length = 0;
  copied = [];
  copyWorks = true;
  return loadWithStubs<typeof import("../src/lib/slower-notice-toast.ts")>(
    new URL("../src/lib/slower-notice-toast.ts", import.meta.url),
    {
      "@/i18n": { translate: (key: string) => key },
      "@/lib/copy-to-clipboard": {
        copyToClipboard: async (text: string) => {
          copied.push(text);
          return copyWorks;
        },
      },
      "@/lib/toast": { toast },
    },
  ).showSlowerNotice;
}

test("no notice shows nothing", () => {
  const show = page();
  show("Slow", {});
  show("Slow", { slower_notice: null, slower_command: null });
  assert.deepEqual(calls, []);
});

test("a closed hint stays away for later loads, a new reason shows", () => {
  const show = page();
  show("Slow", { slower_notice: "A" });
  show("Slow", { slower_notice: "A" });
  assert.equal(calls.length, 2);
  assert.equal(hint(0).id, hint(1).id);
  assert.equal(hint(0).action, undefined);
  hint(0).onDismiss();
  show("Slow", { slower_notice: "A" });
  assert.equal(calls.length, 2);
  show("Slow", { slower_notice: "B" });
  assert.equal(calls.length, 3);
});

test("the button copies the command alone and keeps the hint when that fails", async () => {
  const show = page();
  show("Slow", {
    slower_notice: `Install it: ${COMMAND}, then restart Studio.`,
    slower_command: COMMAND,
  });
  const { action } = hint(0);
  assert.ok(action);
  let kept = 0;
  const event = { preventDefault: () => kept++ };
  copyWorks = false;
  await action.onClick(event);
  assert.deepEqual(
    calls.slice(1).map((call) => call.kind),
    ["error"],
  );
  copyWorks = true;
  await action.onClick(event);
  assert.deepEqual(
    calls.slice(2).map((call) => call.kind),
    ["dismiss", "success"],
  );
  assert.deepEqual(copied, [COMMAND, COMMAND]);
  assert.equal(kept, 2);
});
