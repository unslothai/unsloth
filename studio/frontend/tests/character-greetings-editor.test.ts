// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { blankDraft, MAX_ALTERNATE_GREETINGS, toSavePayload } from "../src/features/characters/draft.ts";
import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { enText } from "./helpers/en-text.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

async function editor(firstMes = "", alternateGreetings: string[] = [], kind: "character" | "assistant" = "assistant") {
  const draft = { ...blankDraft(kind), firstMes, alternateGreetings };
  const shared = { react, "react/jsx-runtime": jsxRuntime, "@/i18n": { useT: () => enText } };
  const greetings = loadWithStubs<Props>(
    new URL("../src/features/characters/components/editor/greetings-editor.tsx", import.meta.url),
    loose({ ...shared, "../../draft": { MAX_ALTERNATE_GREETINGS } }),
  );
  const { CharacterEditorPage } = loadWithStubs<Props>(
    new URL("../src/features/characters/pages/character-editor-page.tsx", import.meta.url),
    loose({
      ...shared,
      "../components/editor/greetings-editor": greetings,
      "../hooks/use-character-draft": {
        useCharacterDraft: () => ({
          draft,
          blocker: {},
          set: (key: string, value: unknown) => Object.assign(draft, { [key]: value }),
        }),
      },
    }),
  );
  const view = open(CharacterEditorPage, () => ({ characterId: null, newKind: kind }));
  await view.settle();
  return { view, draft };
}

test("an assistant with one greeting can add another and remove it again", async () => {
  const { view, draft } = await editor("Welcome");
  await view.click("Add a greeting");
  assert.deepEqual(draft.alternateGreetings, [""]);
  await view.click("Remove this greeting");
  assert.deepEqual(draft.alternateGreetings, []);
  assert.ok(view.enabled("Add a greeting"));
});

test("an assistant without a greeting still has no opening section, and a character does", async () => {
  assert.equal((await editor()).view.has("Add a greeting"), false);
  assert.ok((await editor("", [], "character")).view.has("Add a greeting"));
});

test("editing a new alternate preserves an assistant's imported greetings and opening message", async () => {
  const { view, draft } = await editor("Welcome", ["Hi"]);
  assert.ok(view.has("Add a greeting"));
  await view.click("Add a greeting");
  const field = view.find("Textarea", { "aria-label": "Opening message" })[0];
  assert.equal(field.props.value, "");
  field.props.onChange({ target: { value: "Hello" } });
  await view.settle();
  const { fields } = toSavePayload(draft);
  assert.equal(fields.firstMes, "Welcome");
  assert.deepEqual(fields.alternateGreetings, ["Hi", "Hello"]);
});

for (const [kind, label, plain] of [
  ["assistant", "Opening message", "characters.assistants.openingHint"],
  ["character", "Greetings", "characters.editor.greetingsHint"],
] as const) {
  test(`the ${kind} hint names the first non-empty greeting, not the tab being edited`, async () => {
    const { view } = await editor("  ", ["", "Hello"], kind);
    const opens = (greeting: string) =>
      view.find("p", { children: enText("characters.editor.greetingsOpenWith", { greeting }) }).length;
    assert.equal(opens("Alt 2"), 1);
    view.find("Textarea", { "aria-label": label })[0].props.onChange({ target: { value: "Welcome" } });
    await view.settle();
    assert.equal(opens("Main"), 1);
    view.find("button", { role: "tab" })[2].props.onClick();
    await view.settle();
    assert.equal(view.find("Textarea", { "aria-label": label })[0].props.value, "Hello");
    assert.equal(opens("Main"), 1);
  });

  test(`the ${kind} hint stays plain until a second greeting has text`, async () => {
    const { view } = await editor("Welcome", [""], kind);
    assert.equal(view.find("p", { children: enText(plain) }).length, 1);
  });
}

test("the assistant editor enforces the character card greeting limit", async () => {
  const { view } = await editor("Hi", Array(MAX_ALTERNATE_GREETINGS).fill("Hello"));
  assert.ok(view.has("Add a greeting"));
  assert.equal(view.enabled("Add a greeting"), false);
});
