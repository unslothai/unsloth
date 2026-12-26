// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { statSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import {
  balancedRows,
  gridRows,
  justifiedRows,
  visibleRows,
  wideScale,
} from "../src/features/create/wall-layout.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { pastPrompts, tileMembers, wallItems, wallPrompt, wallRatio, wallStacks } =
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

test("one viewer: the Library and all three Create pages open the same one, and none draws its own", () => {
  for (const file of [
    "features/library/library-page.tsx",
    "features/create/wall-viewer.tsx",
  ])
    assert.match(readSrc(file), /<LibraryItemViewer/, file);
  for (const page of ["images/images", "video/video", "audio/audio"]) {
    const src = readSrc(`features/${page}-page.tsx`);
    assert.match(src, /<WallViewer/, page);
    assert.doesNotMatch(src, /<MediaViewer|<StripSelectionBar/, page);
  }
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

test("each Create page lists its tools down its left side, never inside the prompt bar", () => {
  for (const page of ["images/images", "video/video", "audio/audio"]) {
    const src = readSrc(`features/${page}-page.tsx`);
    // Pictures run under the menu; a clip's play button would be hidden by it.
    const floats = page !== "audio/audio";
    assert.match(src, floats ? /TOOL_RAIL_OVER[,)]/ : /TOOL_RAIL_PANE[,)]/, page);
    assert.equal(/<ToolRail \{\.\.\.tools\} floating=\{true\}/.test(src), floats, page);
    // A phone has no room for the rail.
    assert.match(
      src,
      /<ToolBar \{\.\.\.tools\} dataTour="[\w-]+" \/>\s*<(?:form|div)\s[\s\S]{0,120}COMPOSER_CARD/,
      page,
    );
    assert.match(src, /modelPicker/, page);
  }
});

test("settings are one list, with Advanced closed at its end", () => {
  assert.match(
    readSrc("features/create/create-store.ts"),
    /setPanelOpen: \(panelOpen\) => set\(\{ panelOpen, advancedOpen: false \}\)/,
  );
  for (const page of ["images/images", "video/video"]) {
    const src = readSrc(`features/${page}-page.tsx`);
    assert.equal(src.match(/<AdvancedSettings\s/g)?.length, 1, page);
    assert.match(
      src,
      /<\/AdvancedSettings>\s*\)\}\s*<\/div>\s*<\/CreatePanel>/,
      page,
    );
  }
});

test("a tile offers its favorite, one action and its menu, and says what its count counts", () => {
  const wall = readSrc("features/create/media-wall.tsx");
  assert.doesNotMatch(wall, /Make a video|Use this prompt/);
  // The menu and the star at the top right, the star last so it never moves, the count and the action at the bottom right.
  assert.match(
    wall,
    /absolute top-2 right-2 flex[\s\S]*<WallTileMenu[\s\S]*icon=\{StarPointedIcon\}[\s\S]*absolute right-2 bottom-2 flex[\s\S]*\{versions\} versions[\s\S]*icon=\{action\.icon\}/,
  );
  assert.match(wall, /\{versions\} versions/);
});

test("a click leaves no buttons on a tile, the keyboard still shows them", () => {
  const wall = readSrc("features/create/media-wall.tsx");
  assert.doesNotMatch(wall, /focus-within/);
  assert.match(wall, /const ON_HOVER =\s*"opacity-0 transition-opacity group-data-\[keyboard\]\/tile:opacity-100 group-hover\/tile:opacity-100";/);
  assert.match(wall, /onPointerDown=\{\(\) => \{\s*clicked\.current = true;\s*setKeyboard\(false\);/);
  assert.match(wall, /onFocus=\{\(\) => setKeyboard\(!clicked\.current\)\}/);
});

test("pictures run past the prompt bar, which has Chat's shadow in light and an edge in dark", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  const dock = layout.slice(layout.indexOf("export function CreateDock("), layout.indexOf("export function RatioGlyph("));
  assert.doesNotMatch(dock, /gradient|shadow/);
  // Out of the way of the one an open picture or video has.
  assert.match(dock, /s\.viewing !== null && !s\.viewing\.startsWith\("audio:"\)/);
  assert.match(dock, /covered && "invisible opacity-0"/);
  const css = readSrc("features/create/create.css");
  assert.match(css, /\.create-dock \{[\s\S]*?--from: calc\(var\(--wall-rail, var\(--tool-rail, 0px\)\) \+ var\(--create-edge\)\);/);
  assert.match(css, /\n\.dark \.create-dock \{\s*--composer-shadow: 0 0 0 1px/);
});

test("the top bar is a clean edge: pictures stop under it, at a line shown once scrolled", () => {
  const wall = readSrc("features/create/media-wall.tsx");
  assert.match(wall, /data-shown=\{scrolled \|\| undefined\}\s*className="[^"]*top-\(--create-top\) z-10 h-px bg-border opacity-0/);
  assert.match(wall, /overflow-x-hidden [^"]*mt-\(--create-top\) pt-1 /);
  assert.doesNotMatch(readSrc("features/create/create.css"), /create-top-fade/);
});

test("up in an empty prompt walks back through what was made, each prompt once", () => {
  const made = (id: string, prompt: string, createdAt: number) =>
    item(id, { createdAt, media: { prompt } } as Partial<LibraryItem>);
  assert.deepEqual(
    pastPrompts(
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
    ),
    ["a fox", "a barn"],
  );
});

test("a tool opened before the gallery loads takes the picture the stage then shows", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(
    page,
    /pictureAwaited\.current = next !== "create" && !stagePicture;/,
  );
  assert.match(
    page,
    /if \(workflow !== "create" && !initImage\) takePicture\(stagePicture\);/,
  );
});

test("prompt bar settings open over the bar, never on top of it", () => {
  const composer = readSrc("features/create/composer.tsx");
  assert.match(composer, /<PopoverAnchor virtualRef=\{spot\} \/>/);
  for (const file of [
    "features/create/add-menu.tsx",
    "features/audio/components/audio-source-input.tsx",
  ])
    assert.doesNotMatch(readSrc(file), /<PopoverContent/, file);
});

test("tiles grow on a very wide wall, slower than it does, and never shrink", () => {
  assert.equal(wideScale(360), 1);
  assert.equal(wideScale(1400), 1);
  assert.ok(wideScale(2280) > 1.2 && wideScale(2280) < 2280 / 1400);
  assert.equal(wideScale(9000), 1.6);
});

test("the settings panel sits beside the results, or over them, by the room there is", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  assert.match(layout, /"@max-\[56rem\]:absolute [^"]*@max-\[56rem\]:right-0/);
  assert.match(layout, /"@max-\[44rem\]:w-\[min\([^"]*90%\)\]/);
  assert.match(layout, /aria-label="Close settings"[\s\S]{0,200}@max-\[56rem\]:block/);
});

test("one plus adds pictures, clips and recordings on every page", () => {
  const files = ["images/images-page", "video/video-page", "audio/audio-page"];
  for (const file of files) {
    const page = readSrc(`features/${file}.tsx`);
    assert.equal(page.match(/<AddMenu/g)?.length, 1, file);
  }
  const video = readSrc("features/video/video-page.tsx");
  // What the model cannot take says so instead of leaving.
  assert.match(video, /blocked: supportsLastFrame \? undefined : otherModel/);
  // Each recording goes to a card that exists.
  const audio = readSrc("features/audio/audio-page.tsx");
  const cards = [...audio.matchAll(/addRecording\("(\w+)", "([\w-]+)"/g)];
  assert.equal(cards.length, 5);
  for (const [, tool, card] of cards)
    assert.match(
      readSrc(`features/audio/pages/${tool}-page.tsx`),
      new RegExp(`id="${card}"`),
    );
});

test("an empty prompt shows where the picture it needs goes", () => {
  const images = readSrc("features/images/images-page.tsx");
  assert.match(images, /<ComposerSlot \{\.\.\.WORKFLOW_SLOTS\[workflow\]\}/);
  // The slot follows the box it sits over, which a space as placeholder leaves empty.
  assert.match(images, /placeholder=\{missingPicture \? " " :/);
  const composer = readSrc("features/create/composer.tsx");
  assert.match(composer, /COMPOSER_INPUT =\s+"peer /);
  assert.match(composer, /peer-placeholder-shown:visible/);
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

test("an empty gallery shows examples, small enough to ship", () => {
  const examples = readSrc("features/images/examples/index.ts");
  // One opens large before anything is written, and its composer steps aside like any picture's.
  assert.match(readSrc("features/create/wall-viewer.tsx"), /!isExampleKey\(s\.viewing\)/);
  const files = [...examples.matchAll(/from "\.\/([\w-]+\.webp)"/g)];
  assert.ok(files.length >= 12);
  const folder = new URL("../src/features/images/examples/", import.meta.url);
  const bytes = files.reduce(
    (sum, [, name]) => sum + statSync(new URL(name, folder)).size,
    0,
  );
  assert.ok(bytes < 3_000_000, `${bytes} bytes`);
  const wall = readSrc("features/create/media-wall.tsx");
  // Never while the user's own are still loading.
  assert.match(wall, /status === "idle" \|\| status === "loading"\) return;/);
  // A tool with no picture offers them too, and a starred one is among the favorites.
  assert.match(wall, /if \(forTool\) some = kept;/);
  assert.match(wall, /starredExamples\.includes\(id\)/);
});
