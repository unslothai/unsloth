// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./bundler-resolver.mjs", import.meta.url);
const { columnCount } = await import("../src/features/create/wall-layout.ts");

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("a very wide wall gets more columns, never larger pictures without end", () => {
  assert.equal(columnCount(260, 260, 1112), 4);
  assert.equal(columnCount(260, 260, 1640), 4);
  const wide = [2280, 3160, 4840].map((width) => columnCount(260, 260, width));
  assert.deepEqual(wide, [...wide].sort((a, b) => a - b));
  for (const width of [2280, 3160, 4840]) assert.ok(width / columnCount(260, 260, width) < 500);
});

test("a phone's wall keeps two columns", () => {
  assert.equal(columnCount(260, 260, 288), 2);
  assert.equal(columnCount(260, 260, 398), 2);
});

test("menu and strip stand beside the picture on a low screen as on a wide one", () => {
  const css = read("index.css");
  for (const name of ["beside", "under", "low"]) assert.match(css, new RegExp(`@custom-variant ${name} `));
  for (const file of ["create/create-tools.tsx", "create/single-stage.tsx", "create/picture-thumbs.tsx"]) {
    const source = read(`features/${file}`);
    assert.match(source, /beside:|under:/);
    assert.doesNotMatch(source, /@(max-)?\[44rem\]:/, `${file} would tell the two apart another way`);
  }
});

test("both strips stay near the picture on a very wide screen", () => {
  const place = "right-[max(var(--create-edge),calc(50%-60rem*var(--ui-space-scale,1)))]";
  for (const file of ["create/single-stage.tsx", "create/picture-thumbs.tsx"])
    assert.ok(read(`features/${file}`).includes(place), file);
});

test("the small player keeps off the side menu and follows a page that comes late", () => {
  const source = read("features/audio/records/now-playing.tsx");
  assert.match(source, /querySelector\("\.create-rail"\)/);
  assert.match(source, /new MutationObserver/);
});

test("Story and Podcast show the words on a phone held sideways", () => {
  const source = read("features/audio/story/story-stage.tsx");
  assert.match(source, /size\.height < 480 && size\.width >= 600/);
  assert.match(source, /size\.width < 900 && !onSide/);
});

test("a drawn wave does not hold its page wide", () => {
  const source = read("features/audio/simple/wave.tsx");
  assert.match(source, /"absolute inset-y-0 left-0", !pick/);
  assert.match(source, /ref=\{played\} className="absolute/);
});

test("a scrollbar counts as the page's edge only where there is room and no settings beside it", () => {
  const source = read("features/audio/simple/simple-page.tsx");
  assert.match(source, /GUTTER = "\[scrollbar-gutter:stable_both-edges\]"/);
  assert.match(source, /GUTTER_ROOMY = "@min-\[56rem\]\/simple:\[scrollbar-gutter:stable\]"/);
  assert.match(source, /cn\(GUTTER, !settingsOpen && GUTTER_ROOMY\)/);
  assert.equal(source.match(/^ +gutter,$/gm)?.length, 2, "the clips and the player under them");
});

test("a video's time is at the foot of its tile, clear of the star and the buttons", () => {
  const source = read("features/create/media-wall.tsx");
  const foot = source.slice(source.indexOf("function TileFoot("), source.indexOf("function TileFoot(") + 900);
  assert.match(foot, /absolute bottom-2 left-3\.5/);
  assert.equal(source.match(/clockText\(seconds\)/g)?.length, 1);
});

test("on a phone the composer keeps one row of buttons", () => {
  const composer = read("features/create/composer.tsx");
  assert.match(composer, /COMPOSER_ROW =\s*"[^"]*@max-\[44rem\]\/composer:grid /);
  assert.doesNotMatch(read("features/create/create.css"), /\.create-chips[^}]*flex-basis: 100%/);
  for (const page of ["images/images-page.tsx", "video/video-page.tsx"])
    assert.match(read(`features/${page}`), /<DictateButton [^>]*className=\{PHONE_HIDDEN\}/, page);
});

test("the model button and the run button show where the keyboard is", () => {
  const css = read("features/create/create.css");
  assert.match(css, /:is\(\.unsloth-model-selector-trigger, \.aui-composer-send\):focus-visible \{\s*box-shadow:/);
});
