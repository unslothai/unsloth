// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  editHistoryCommand,
  isEditableTarget,
  watchDesktopEditHistory,
} from "../src/lib/desktop-edit-history.ts";

const MAIN = await readFile(
  new URL("../src/main.tsx", import.meta.url),
  "utf8",
);

const chord = (key: string, options: Partial<KeyboardEvent> = {}) => ({
  key,
  code: `Key${key.toUpperCase()}`,
  ctrlKey: true,
  altKey: false,
  metaKey: false,
  shiftKey: false,
  ...options,
});

function field(tagName: string, options: Record<string, unknown> = {}) {
  const { type, ...rest } = options;
  return {
    tagName,
    isContentEditable: false,
    disabled: false,
    readOnly: false,
    getAttribute: (name: string) =>
      name === "type" ? ((type as string) ?? null) : null,
    ...rest,
  };
}

test("Ctrl+Z undoes; Ctrl+Shift+Z and Ctrl+Y redo", () => {
  assert.equal(editHistoryCommand(chord("z")), "undo");
  assert.equal(editHistoryCommand(chord("Z", { shiftKey: true })), "redo");
  assert.equal(editHistoryCommand(chord("y")), "redo");
  assert.equal(editHistoryCommand(chord("Y", { shiftKey: true })), null);
  assert.equal(editHistoryCommand(chord("z", { ctrlKey: false })), null);
  assert.equal(editHistoryCommand(chord("z", { altKey: true })), null);
  assert.equal(editHistoryCommand(chord("z", { metaKey: true })), null);
  assert.equal(editHistoryCommand(chord("a")), null);
});

test("the typed letter decides on Latin layouts, the key position on others", () => {
  // AZERTY types z on the US W key and w on the US Z key.
  assert.equal(editHistoryCommand(chord("z", { code: "KeyW" })), "undo");
  assert.equal(editHistoryCommand(chord("w", { code: "KeyZ" })), null);
  // Russian: the Z key types я.
  assert.equal(editHistoryCommand(chord("я", { code: "KeyZ" })), "undo");
  assert.equal(editHistoryCommand(chord("н", { code: "KeyY" })), "redo");
});

test("only text fields take the chord", () => {
  assert.equal(
    isEditableTarget(field("TEXTAREA") as unknown as EventTarget),
    true,
  );
  assert.equal(
    isEditableTarget(field("INPUT") as unknown as EventTarget),
    true,
  );
  assert.equal(
    isEditableTarget(
      field("INPUT", { type: "search" }) as unknown as EventTarget,
    ),
    true,
  );
  assert.equal(
    isEditableTarget(
      field("DIV", { isContentEditable: true }) as unknown as EventTarget,
    ),
    true,
  );
  assert.equal(
    isEditableTarget(
      field("INPUT", { type: "checkbox" }) as unknown as EventTarget,
    ),
    false,
  );
  assert.equal(
    isEditableTarget(
      field("TEXTAREA", { readOnly: true }) as unknown as EventTarget,
    ),
    false,
  );
  assert.equal(
    isEditableTarget(
      field("INPUT", { disabled: true }) as unknown as EventTarget,
    ),
    false,
  );
  assert.equal(
    isEditableTarget(field("BUTTON") as unknown as EventTarget),
    false,
  );
  assert.equal(isEditableTarget(null), false);
});

test("the watcher runs the editing command unless the page or a shortcut took the key", () => {
  const target = new EventTarget();
  const ran: string[] = [];
  const taken = new Set<string>();
  watchDesktopEditHistory(
    target as unknown as Window,
    { execCommand: (command: string) => ran.push(command) > 0 },
    (value) => taken.has(value),
  );
  const press = (
    key: string,
    options: Record<string, unknown> = {},
    eventTarget: unknown = field("TEXTAREA"),
    handled = false,
  ) => {
    const event = Object.assign(new Event("keydown", { cancelable: true }), {
      ...chord(key),
      isComposing: false,
      ...options,
    });
    Object.defineProperty(event, "target", { value: eventTarget });
    if (handled) event.preventDefault();
    target.dispatchEvent(event);
    return event.defaultPrevented;
  };

  assert.equal(press("z"), true);
  assert.equal(press("z", { shiftKey: true }), true);
  assert.equal(press("y"), true);
  assert.deepEqual(ran, ["undo", "redo", "redo"]);

  press("z", {}, field("BUTTON"));
  press("z", { isComposing: true });
  press("z", {}, field("TEXTAREA"), true);
  taken.add("Mod+KeyZ");
  assert.equal(press("z"), false);
  assert.equal(press("y"), true);
  assert.deepEqual(ran, ["undo", "redo", "redo", "redo"]);
});

test("only the Linux desktop app installs it", () => {
  const at = MAIN.indexOf("watchDesktopEditHistory(");
  assert.ok(at > 0);
  const guard = MAIN.lastIndexOf("if (", at);
  assert.match(
    MAIN.slice(guard, at),
    /isTauri && document\.documentElement\.classList\.contains\("render-linux"\)/,
  );
});
