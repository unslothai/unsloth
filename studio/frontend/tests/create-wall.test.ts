// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, statSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import {
  acrossRows,
  balancedRows,
  gridRows,
  justifiedRows,
  visibleRows,
  wideScale,
} from "../src/features/create/wall-layout.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { pastPromptItems, tileMembers, wallItems, wallPrompt, wallRatio, wallStacks } =
  await import("../src/features/create/wall-items.ts");

const item = (id: string, extra: Partial<LibraryItem> = {}) =>
  ({
    id,
    name: `${id}.png`,
    source: "generated",
    archived: false,
    createdAt: 0,
    ...extra,
  }) as LibraryItem;
const ids = (items: LibraryItem[]) => items.map(({ id }) => id);

test("every full row fills the width and keeps its shapes; the last row keeps the asked height", () => {
  const ratios = [1, 16 / 9, 2 / 3, 1, 3 / 2, 1, 1, 2, 1];
  const rows = justifiedRows(ratios, 900, 240, 8);
  assert.deepEqual(
    rows.flatMap(({ from, to }) => ratios.slice(from, to)),
    ratios,
  );
  for (const { from, widths, height } of rows.slice(0, -1)) {
    const used =
      widths.reduce((sum, width) => sum + width, 0) + 8 * (widths.length - 1);
    assert.ok(Math.abs(used - 900) < 0.01 && height <= 240);
    widths.forEach((width, i) =>
      assert.ok(Math.abs(width / height - ratios[from + i]) < 0.01),
    );
  }
  assert.equal(justifiedRows([1], 900, 240, 8)[0].height, 240);
  assert.ok(
    justifiedRows([40], 300, 240, 8)[0].widths[0] <= 300,
    "an extreme panorama stays on the page",
  );
  assert.deepEqual(justifiedRows(ratios, 0, 240, 8), []);
});

test("only the rows near the viewport render", () => {
  const rows = justifiedRows(
    Array.from({ length: 400 }, () => 1),
    800,
    200,
    0,
  );
  const shown = visibleRows(rows, 10_000, 600);
  assert.ok(
    shown.length < 12 &&
      shown.some((row) => row.top <= 10_000 && row.top + row.height > 10_000),
  );
});

test("up and down go to the tile most nearly above or below", () => {
  const row = (from: number, widths: number[]) => ({
    from,
    to: from + widths.length,
    top: 0,
    height: 100,
    widths,
  });
  const rows = [row(0, [100, 100, 400]), row(3, [300, 300]), row(5, [100])];
  assert.equal(acrossRows(rows, 0, 1), 3);
  assert.equal(acrossRows(rows, 2, 1), 4);
  assert.equal(acrossRows(rows, 4, 1), 5);
  assert.equal(acrossRows(rows, 3, -1), 1);
  assert.equal(acrossRows(rows, 1, -1), null);
  assert.equal(acrossRows(rows, 5, 1), null);
});

test("sounds sit in even cells", () => {
  const rows = gridRows(5, 1000, 300, 130, 8);
  assert.deepEqual(
    rows.map(({ from, to, top }) => [from, to, top]),
    [
      [0, 3, 0],
      [3, 5, 138],
    ],
  );
  assert.equal(rows[0].widths[0] * 3 + 16, 1000);
  assert.equal(rows[1].widths[0], rows[0].widths[0]);
  assert.deepEqual(gridRows(5, 0, 300, 130, 8), []);
});

test("the wall shows generated media, newest first, with a split song as one tile", () => {
  const library = [
    item("image:a", {
      createdAt: 1,
      media: {
        width: 1024,
        height: 512,
        prompt: "A red fox",
        durationS: null,
        draft: false,
      },
    }),
    item("video:b", { createdAt: 3 }),
    item("audio:c", {
      createdAt: 2,
      audio: { groupId: "song" } as LibraryItem["audio"],
    }),
    item("audio:d", {
      createdAt: 2,
      audio: { groupId: "song" } as LibraryItem["audio"],
    }),
    item("image:upload", { source: "uploaded" as LibraryItem["source"] }),
    item("image:old", { archived: true }),
    item("file:notes"),
  ];
  assert.deepEqual(ids(wallItems(library)), [
    "video:b",
    "audio:c",
    "image:a",
  ]);
  assert.deepEqual(ids(wallItems(library, { kind: "audio" })), ["audio:c"]);
  assert.deepEqual(
    ids(wallItems(library, { starred: new Set(["video:b"]) })),
    ["video:b"],
  );
  assert.deepEqual(ids(wallItems(library, { query: " FOX red" })), [
    "image:a",
  ]);
  assert.deepEqual(ids(wallItems(library, { query: "blue" })), []);
  assert.equal(wallRatio(library[0]), 2);
  assert.equal(wallRatio(library[1]), 16 / 9);
  assert.equal(wallPrompt(library[1]), "video:b");
});

const media = (extra: object) =>
  ({ media: { prompt: "", ...extra } }) as Partial<LibraryItem>;

test("results follow their dragged or saved place, and nothing is pinned ahead", () => {
  const library = [
    item("image:new", media({ orderAt: 30 })),
    item("video:dragged", media({ orderAt: 40 })),
    item("audio:old", media({ orderAt: 10 })),
  ];
  assert.deepEqual(ids(wallItems(library)), [
    "video:dragged",
    "image:new",
    "audio:old",
  ]);
});

test("an edit stacks on its original, and the filters tell the two apart", () => {
  const library = [
    item("image:c", {
      createdAt: 3,
      ...media({ edited: true, sourceId: "b" }),
    }),
    item("image:b", {
      createdAt: 2,
      ...media({ edited: true, sourceId: "a" }),
    }),
    item("image:upload-edit", { createdAt: 1.5, ...media({ edited: true }) }),
    item("image:a", { createdAt: 1, ...media({}) }),
    item("video:v", { createdAt: 0 }),
  ];
  const wall = wallItems(library);
  assert.deepEqual(
    wallStacks(wall, true).map(({ item: { id }, versions }) => [
      id,
      ids(versions),
    ]),
    [
      ["image:c", ["image:c", "image:b", "image:a"]],
      ["image:upload-edit", ["image:upload-edit"]],
      ["video:v", ["video:v"]],
    ],
  );
  assert.equal(wallStacks(wall, false).length, 5);
  assert.deepEqual(ids(wallItems(library, { origin: "created" })), [
    "image:a",
  ]);
  assert.equal(wallItems(library, { origin: "edits" }).length, 3);
});

test("a song's tile acts on every stem that is still there", () => {
  const stem = (id: string, extra = {}) =>
    item(id, { audio: { groupId: "song" } as LibraryItem["audio"], ...extra });
  const library = [
    stem("audio:1"),
    stem("audio:2"),
    stem("audio:3", { archived: true }),
    item("audio:x"),
  ];
  assert.deepEqual(ids(tileMembers(library[0], library)), [
    "audio:1",
    "audio:2",
  ]);
  assert.deepEqual(ids(tileMembers(library[3], library)), ["audio:x"]);
});

test("Enhance finishes a draft with the words it was drawn from, never a second rewrite", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(
    page,
    /exactCaption\.current = image\.enhanced_prompt\?\.trim\(\) \|\| image\.prompt;/,
  );
  assert.match(page, /upsamplerCapability, enhanceOn && exact === null\)/);
  assert.match(page, /\{ prompt: exact, saved_prompt: prompt\.trim\(\) \}/);
});

test("up in an empty prompt walks back through what was made, each prompt once", () => {
  const made = (id: string, prompt: string, createdAt: number) =>
    item(id, { createdAt, media: { prompt } } as Partial<LibraryItem>);
  assert.deepEqual(
    pastPromptItems(
      [
        made("image:1", "a fox", 1),
        made("image:3", " a fox ", 3),
        made("image:2", "a barn", 2),
        made("video:4", "a wave", 4),
        item("image:5", { createdAt: 5 }),
        item("image:6", {
          createdAt: 6,
          source: "uploaded",
          media: { prompt: "not made here" },
        } as Partial<LibraryItem>),
      ],
      "image",
    ).map((made) => wallPrompt(made).trim()),
    ["a fox", "a barn"],
  );
});

test("tiles grow on a very wide wall, slower than it does, and never shrink", () => {
  assert.equal(wideScale(360), 1);
  assert.equal(wideScale(1400), 1);
  assert.ok(wideScale(2280) > 1.2 && wideScale(2280) < 2280 / 1400);
  assert.equal(wideScale(9000), 1.6);
});

test("a recording picked in the prompt bar goes to a card that exists", () => {
  const audio = readSrc("features/audio/audio-page.tsx");
  const cards = [...audio.matchAll(/addRecording\("(\w+)", "([\w-]+)"/g)];
  assert.equal(cards.length, 5);
  for (const [, tool, card] of cards)
    assert.match(
      readSrc(`features/audio/pages/${tool}-page.tsx`),
      new RegExp(`id="${card}"`),
    );
});

test("the examples fill every row to its end", () => {
  const ratios = [1.33, 0.75, 1.75, 0.75, 1.75, 1, 1, 0.75, 0.75, 1.75, 1];
  for (const width of [360, 900, 1400, 2400]) {
    const rows = balancedRows(ratios, width, 240, 8);
    assert.deepEqual([rows[0].from, rows.at(-1)?.to], [0, ratios.length]);
    for (const { widths, height } of rows) {
      const across = widths.reduce((a, b) => a + b, 8 * (widths.length - 1));
      assert.ok(Math.abs(across - width) < 0.01);
      assert.ok(height > 120 && height < 480, `${height} at ${width}`);
    }
  }
});

test("the example pictures stay small enough to ship", () => {
  const folder = new URL("../src/features/images/examples/", import.meta.url);
  const files = readdirSync(folder).filter((name) => name.endsWith(".webp"));
  const bytes = files.reduce(
    (sum, name) => sum + statSync(new URL(name, folder)).size,
    0,
  );
  assert.ok(files.length > 0 && bytes < 3_000_000, `${bytes} bytes`);
});

test("a menu over the prompt bar moves up when the bar grows", () => {
  const popover = readSrc("features/create/composer.tsx")
    .split("export function ComposerPopover")[1]
    .split("export function ")[0];
  assert.match(
    popover,
    /get contextElement\(\) \{\s*return button\.current\?\.closest\("\.create-composer"\)/,
  );
});

test("an icon on its own in the prompt bar is round", () => {
  const css = readSrc("features/create/create.css");
  assert.match(
    css,
    /button:has\(> \[data-chip-name\]\) \{\s*width: calc\(34px[^}]*padding-inline: 0;/,
  );
  assert.match(readSrc("features/create/composer.tsx"), /COMPOSER_CHIP =\s*"h-\[calc\(34px/);
});

test("glass gets more body on the pages where pictures scroll behind it", () => {
  for (const page of ["images", "video", "audio"])
    assert.match(
      readSrc(`features/${page}/${page}-page.tsx`),
      /useOverPictures\(active\);/,
    );
  const css = readSrc("features/create/create.css");
  assert.match(
    css,
    /html\[data-glass\]\[data-over-pictures\] \{\s*--glass-composer-floor/,
  );
  assert.match(
    readSrc("features/create/over-pictures.ts"),
    /owners\.size === 0\) document\.documentElement\.removeAttribute/,
  );
});

test("the bare phone header leaves the tabs under it sharp in glass mode", () => {
  assert.match(
    readSrc("components/navbar.tsx"),
    /data-floating-bar=\{title === null \|\| undefined\}/,
  );
  assert.match(readSrc("index.css"), /\.sticky\[data-floating-bar\]/);
});

test("the tools and the picture strip share one glass pane", () => {
  for (const file of ["create-tools", "picture-thumbs"])
    assert.match(
      readSrc(`features/create/${file}.tsx`),
      /create-pane (rounded-xl )?bg-card/,
    );
  // The page's --card is see-through in glass, so the fill starts from the solid one.
  assert.match(
    readSrc("features/create/create.css"),
    /--lift: color-mix\(\s*in oklab,\s*var\(--glass-page-card\)/,
  );
});

test("the Library shows the examples by the same rule as Create", () => {
  const source = readSrc("features/create/library-examples.tsx");
  assert.match(source, /\["images", "suggested", "all"\]\.includes\(tab\)/);
  assert.match(source, /if \(!starred && items\.some\(madeHere\)\) return \[\];/);
  assert.match(source, /!starred \|\| marks\[example\.id\] === "starred"/);
  const page = readSrc("features/library/library-page.tsx");
  assert.match(page, /\{!onlyExamples && renderBody\(\)\}/);
  // A prompt picked there has to reach the prompt bar once Images is open.
  assert.match(
    readSrc("features/images/images-page.tsx"),
    /takeExample\(pendingExample\.example, pendingExample\.use\)/,
  );
});

test("the tools are glass over pictures only", () => {
  const css = readSrc("features/create/create.css");
  const over = css.match(/^[^\n]*\.create-rail-over[^\n]*\{$/gm) ?? [];
  assert.ok(over.length >= 3);
  for (const rule of over.filter((rule) => !rule.includes("button")))
    assert.match(rule, /\[data-filled\]|^\s+\.create-rail-over/);
  assert.match(
    readSrc("features/create/media-wall.tsx"),
    /const filled = active && !nothing && !waiting;[\s\S]*setAttribute\("data-filled"/,
  );
});
