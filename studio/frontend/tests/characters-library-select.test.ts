// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) =>
  readFileSync(new URL(path, import.meta.url), "utf8");
const library = read(
  "../src/features/characters/components/characters-library.tsx",
);
const card = read("../src/features/characters/components/character-card.tsx");
const bar = read("../src/features/characters/components/group-select-bar.tsx");
const section = read(
  "../src/features/characters/components/editor/editor-section.tsx",
);
const actions = read("../src/features/characters/actions.ts");

test("collapsed editor sections point their chevron sideways, like lorebook entries", () => {
  assert.match(section, /!open && "-rotate-90 rtl:rotate-90"/);
  assert.doesNotMatch(section, /open && "rotate-180"/);
});

test("the tag strip fades over a long run at its end, with room to scroll the last chip clear", () => {
  assert.match(
    library,
    /\[mask-image:linear-gradient\(to_right,black_calc\(100%-12rem\),transparent\)\]/,
  );
  assert.match(
    library,
    /mr-3 flex min-w-0 flex-1 select-none items-center gap-2 overflow-x-auto py-0\.5 pl-1 pr-20/,
  );
});

test("sorting is the Library's sort menu, after Select", () => {
  assert.doesNotMatch(library, /<SelectTrigger/);
  assert.match(library, /icon=\{SortIcon\}/);
  assert.match(library, /aria-label=\{`\$\{t\("characters\.sort\.label"\)\}: /);
  assert.match(
    library,
    /className="flex size-8 shrink-0 items-center justify-center rounded-full/,
  );
  assert.match(library, /<SortRadio/);
  assert.ok(
    library.indexOf('t("characters.select")') <
      library.indexOf("<DropdownMenu>"),
  );
});

test("a card's hover checkbox in the bottom-right, with Chat in the bottom-left, starts a selection", () => {
  assert.match(
    card,
    /<Checkbox[\s\S]{0,200}onCheckedChange=\{onToggleSelect\}/,
  );
  assert.match(card, /absolute bottom-4 right-3 size-6 rounded-full/);
  assert.match(card, /absolute bottom-3 left-3 rounded-full opacity-0/);
  assert.doesNotMatch(card, /group-hover\/char:pl-11/);
  assert.match(
    card,
    /opacity-0 focus-visible:opacity-100 group-hover\/char:opacity-100 pointer-coarse:hidden/,
  );
  assert.match(
    library,
    /const selecting = selectMode \|\| selected\.length > 0;/,
  );
});

test("an assistant's description makes way for the card's Chat button and checkbox", () => {
  assert.match(card, /"hover:\[--card-note-opacity:0\] has-\[\[data-card-action\]:focus-visible\]:\[--card-note-opacity:0\]"/);
  assert.match(card, /selecting \? "pr-7" : "opacity-\[var\(--card-note-opacity,1\)\]"/);
  assert.match(card, /line-clamp-2 min-h-\[2lh\]/);
  assert.equal(card.match(/data-card-action=\{true\}/g)?.length, 2);
});

test("the selection bar deletes the picked characters after a confirm", () => {
  assert.match(bar, /onClick=\{onDelete\}/);
  assert.match(bar, /overflow-x-auto \[scrollbar-width:none\]/);
  assert.match(bar, /flex -space-x-2 max-sm:hidden/);
  assert.match(bar, /aria-label=\{t\("characters\.clearSelection"\)\}/);
  assert.match(
    library,
    /<ConfirmDestructiveDialog[\s\S]{0,400}characters\.deleteManyTitle/,
  );
  assert.match(library, /deleteCharacters\(selectedCharacters, t\)/);
  assert.match(actions, /export async function deleteCharacters\(/);
  assert.match(
    actions,
    /t\("characters\.deletedMany", \{ count: deleted\.length \}\)/,
  );
  assert.match(actions, /failure \?\?= error;/);
});
