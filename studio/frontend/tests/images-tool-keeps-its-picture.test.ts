// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import * as lib from "../src/features/images/lib/tool-source.ts";
import type { WorkflowId } from "../src/features/images/workflows.ts";
import { readSrc } from "./helpers/kit.ts";

const upload = { image: "data:upload", galleryId: null };
const made = (id: string) => ({ image: `data:${id}`, galleryId: id });

/** The page's part: a tool without a picture of its own takes the one on the stage, unless it is the one it has. */
const page = () => {
  const sources = new lib.ToolSources();
  let shown: { image: string; galleryId: string | null } | null = null;
  let tool: WorkflowId = "create";
  return {
    sources,
    pick: (source: typeof shown) => sources.put(tool, (shown = source), true),
    open: (next: WorkflowId, stage?: ReturnType<typeof made>) => {
      const own = sources.own(next);
      tool = next;
      shown = sources.open(next) ?? shown;
      if (!own && stage && next !== "create" && shown?.image !== stage.image) sources.put(next, (shown = stage), false);
      return next === "create" ? null : (shown?.image ?? null);
    },
  };
};

test("a reference that was picked is there again after Create or another tool", () => {
  for (const reference of [upload, made("a")]) {
    const p = page();
    assert.equal(p.open("reference", made("newest")), "data:newest");
    p.pick(reference);
    const result = made("result");
    p.open("create", result);
    assert.equal(p.open("reference", result), reference.image);
    assert.equal(p.open("inpaint", result), "data:result");
    assert.equal(p.open("reference", result), reference.image);
  }
});

test("a picture that the page took from the stage gives way to a newer one", () => {
  const p = page();
  assert.equal(p.open("edit", made("a")), "data:a");
  p.open("create");
  assert.equal(p.open("edit", made("b")), "data:b");
});

test("a picture from the stage stays once another one was added beside it", () => {
  const p = page();
  p.open("reference", made("a"));
  p.sources.keep("reference");
  p.open("create");
  assert.equal(p.open("reference", made("newest")), "data:a");

  const empty = page();
  empty.open("reference");
  empty.sources.keep("reference");
  empty.open("create");
  assert.equal(empty.open("reference", made("newest")), "data:newest");
});

test("the tools that change a picture go on with the last one picked, Reference has its own", () => {
  const p = page();
  p.open("reference");
  p.pick(made("style"));
  p.open("edit");
  p.pick(made("a"));
  p.open("inpaint");
  p.pick(made("b"));
  assert.equal(p.open("edit"), "data:b");
  assert.equal(p.open("reference"), "data:style");
  assert.equal(p.open("inpaint"), "data:b");
});

test("a picture made in Create after the pick is what Edit, Transform, Inpaint and Extend open with", () => {
  for (const tool of ["edit", "transform", "inpaint", "extend"] as const)
    for (const first of [upload, made("a")]) {
      const p = page();
      p.open(tool);
      p.pick(first);
      p.open("create");
      p.sources.finished("new", "create", "create");
      assert.equal(p.open(tool, made("new")), "data:new", tool);
      // Its own results do not bring the older pick back, and a deleted new picture does.
      p.open("create");
      assert.equal(p.open(tool, made("result")), "data:result", tool);
      p.sources.seen([{ id: "image:new", archived: true }]);
      assert.deepEqual(p.sources.back(tool), first);
      p.open("create");
      assert.equal(p.open(tool, made("result")), first.image, tool);
    }
});

test("a new picture that is deleted before the tool is opened leaves the pick in place", () => {
  const p = page();
  p.open("edit");
  p.pick(made("a"));
  p.open("create");
  p.sources.finished("new", "create", "create");
  p.sources.seen([{ id: "image:new", archived: true }]);
  assert.equal(p.open("edit", made("other")), "data:a");
});

test("the pick stays without a new picture from Create, and in Reference always", () => {
  const p = page();
  p.open("edit");
  p.pick(made("a"));
  p.open("create");
  assert.equal(p.open("edit", made("newest")), "data:a");
  // Made by a tool that changes pictures, or by Create while another tool was open.
  p.open("create");
  p.sources.finished("result", "edit", "create");
  assert.equal(p.open("edit", made("result")), "data:a");
  p.open("inpaint");
  p.sources.finished("late", "create", "inpaint");
  assert.equal(p.open("edit", made("late")), "data:a");

  const q = page();
  q.open("reference");
  q.pick(made("style"));
  q.open("create");
  q.sources.finished("new", "create", "create");
  assert.equal(q.open("reference", made("new")), "data:style");
});

test("a pick after the new picture counts again, and the new picture is the one before it", () => {
  const p = page();
  p.open("edit");
  p.pick(made("a"));
  p.open("create");
  p.sources.finished("new", "create", "create");
  p.open("edit", made("new"));
  p.pick(made("b"));
  p.open("create");
  assert.equal(p.open("edit", made("newest")), "data:b");
  p.sources.seen([{ id: "image:b", archived: true }]);
  assert.deepEqual(p.sources.back("edit"), made("new"));
});

test("a removed or archived picture does not come back", () => {
  const p = page();
  p.open("edit");
  p.pick(made("a"));
  p.pick(null);
  p.open("create");
  assert.equal(p.open("edit", made("b")), "data:b");
  p.pick(made("a"));
  p.open("create");
  const item = (archived: boolean) => [{ id: "image:a", archived }, { id: "image:b", archived: false }];
  p.sources.seen(item(true));
  // Deleted for good: it is in no list any more.
  p.sources.seen([]);
  assert.equal(p.open("edit", made("b")), "data:b");

  const undone = page();
  undone.open("reference");
  undone.pick(made("a"));
  undone.open("create");
  undone.sources.seen(item(true));
  undone.sources.seen(item(false));
  assert.equal(undone.open("reference", made("b")), "data:a");
});

test("a picture that was archived in use, restored and picked again is remembered again", () => {
  const p = page();
  p.open("reference");
  p.pick(made("a"));
  p.sources.seen([{ id: "image:a", archived: true }]);
  assert.equal(p.sources.back("reference"), null);
  p.pick(null);
  p.sources.seen([{ id: "image:a", archived: false }]);
  p.pick(made("a"));
  p.open("create");
  assert.equal(p.open("reference", made("newest")), "data:a");
});

test("when a clicked result is deleted, the picture that was picked before it is back", () => {
  for (const first of [upload, made("a")]) {
    const p = page();
    p.open("edit");
    p.pick(first);
    p.pick(made("result"));
    p.sources.seen([{ id: "image:result", archived: true }]);
    assert.deepEqual(p.sources.back("edit"), first);
    p.sources.seen([{ id: "image:result", archived: false }]);
    p.open("create");
    assert.equal(p.open("edit", made("newest")), first.image);
  }
  // Also where the page took the first one from the stage.
  const p = page();
  p.open("edit", made("a"));
  p.pick(made("result"));
  p.sources.seen([{ id: "image:result", archived: true }]);
  assert.deepEqual(p.sources.back("edit"), made("a"));
  p.pick(null);
  assert.equal(p.sources.back("edit"), null);
});

test("Upscale takes a fresh result, and a tool the new model cannot do hands its picture on", () => {
  const p = page();
  p.open("upscale");
  p.pick(upload);
  p.open("create");
  assert.equal(p.open("upscale", made("old")), "data:upload");
  p.sources.finished("fresh", "transform", "transform");
  p.open("create");
  assert.equal(p.open("upscale", made("fresh")), "data:fresh");

  const q = page();
  q.open("inpaint");
  q.pick(made("a"));
  q.open("reference");
  q.pick(made("b"));
  q.sources.move("inpaint");
  assert.equal(q.open("inpaint"), "data:b");
});

test("the Images page remembers what was picked, and puts it back however the tool is opened", () => {
  const src = readSrc("features/images/images-page.tsx");
  const putBack = src.slice(src.indexOf("const putBack ="), src.indexOf("const watched ="));
  assert.match(putBack, /if \(own\.image !== initImage\) showInit\(own\.image, own\.galleryId \?\? undefined\);/);
  assert.match(putBack, /if \(tool === "reference" \|\| busy === "generating"\) return;\s*if \(own\.galleryId\) showSource\(own\.galleryId\);/);
  const opened = src.slice(src.indexOf("sources.open(workflow)"), src.indexOf("const pickTool ="));
  assert.match(opened, /if \(own\) putBack\(own, workflow\);[\s\S]*?\}, \[workflow\]\);/);
  assert.match(src, /if \(stagePicture && !own && toolTakesStage\(/);
  // Every upload, drop, "Use as reference" and "Edit" goes through handleInitChange; the page's own choice does not.
  assert.match(src, /const handleInitChange = useCallback\(\s*\(dataUrl: string \| null, galleryId\?: string\) => changeInit\(dataUrl, galleryId, true\)/);
  assert.match(src, /const startOnStage = [\s\S]{0,260}?changeInit\(dataUrl, picture\.id, false\);/);
  // A read that ends after the next tool was opened is not that tool's picture.
  assert.match(src, /if \(useImageWorkflowStore\.getState\(\)\.workflow === tool\) changeInit\(/);
  assert.equal(src.match(/sources\.keep\(/g)?.length, 2);
  assert.match(src, /const previous = sources\.back\(workflow\);\s*if \(previous\) return putBack\(previous, workflow\);/);
  assert.match(src, /useLibraryStore\.subscribe\(\(\{ items \}\) => sources\.seen\(items\)\)/);
  assert.equal(src.match(/uploadAside\.current = false;\s*sources\.finished\(\S+\.id, recipeWorkflowTab\(\S+\.workflow\), useImageWorkflowStore\.getState\(\)\.workflow\);/g)?.length, 2);
});
