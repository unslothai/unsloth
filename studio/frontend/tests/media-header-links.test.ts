// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const LINK = readSrc("components/media-page-link.tsx");
const IMAGES = readSrc("features/images/images-page.tsx");
const VIDEO = readSrc("features/video/video-page.tsx");
const STORE = readSrc("features/images/stores/image-workflow-store.ts");

test("media header links are the chat header's icon buttons, without a divider", () => {
  assert.match(
    LINK,
    /export const HEADER_ICON_BUTTON =\s*"flex size-\[calc\(30px\*var\(--ui-space-scale,1\)\)\] shrink-0 cursor-pointer items-center justify-center rounded-\[10px\] text-nav-fg/,
  );
  const iconOnly = LINK.slice(
    LINK.indexOf("if (iconOnly) {"),
    LINK.indexOf("  return (\n    <>"),
  );
  assert.match(iconOnly, /className=\{cn\(\s*HEADER_ICON_BUTTON,/);
  assert.match(iconOnly, /className="size-icon"/);
  assert.doesNotMatch(iconOnly, /w-px|labelClassName/);
});

test("one header for every mode: what to make, then its controls, the model being in the prompt bar", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  const audio = readSrc("features/audio/audio-page.tsx");
  for (const [page, kind] of [
    [IMAGES, "images"],
    [VIDEO, "video"],
  ]) {
    assert.equal(page.match(/<CreateHeader$/gm)?.length, 1, kind);
    assert.match(page, /apart: \{\s*\.\.\.TRAIN_TOOL,/);
    // Training leaves the results, so the way back is a button of its own.
    assert.match(page, /onHome=\{pageMode === [\s\S]{0,160}back=\{pageMode [!=]== "/);
  }
  for (const page of [IMAGES, VIDEO, audio]) {
    assert.doesNotMatch(page, /LibraryPageLink|ApiButton/);
    assert.equal(page.match(/<WallControls\b/g)?.length, 1);
    assert.match(page, /<ComposerModel choosing=\{[a-zA-Z]+\}[\s\S]*?<ModelSelector/);
    assert.equal(page.match(/\{modelPicker\}/g)?.length, 1);
  }
  assert.match(layout, /<MediaSwitch\s+kind=\{kind\}\s+onAgain=\{\(\) => \{\s+if \(back\) onHome\?\.\(\);\s+tools\.onPick\(tools\.tools\[0\]\.id\);/);
  // It is named after the tool in use.
  assert.match(layout, /tools\.tools\.find\(\(tool\) => tool\.id === tools\.value\)\?\.label/);
  assert.match(layout, /<h1[^>]*>\s*\{title\}\s*<\/h1>/);
  // In a slot of one width, so no tool moves the tabs or the search.
  assert.match(layout, /shrink-0 items-center text-ui-25 @min-\[38rem\]\/header:w-\[4\.7em\]/);
  // The header, the pictures and the prompt bar end on one line.
  assert.match(layout, /const HEADER_RIGHT =\s*"var\(--create-edge\) \+ /);
  assert.match(readSrc("features/create/create.css"), /--create-edge: calc\(1\.5rem/);
  assert.match(
    LINK,
    /icon=\{to === "\/images" \? ImageIcon : FlimSlateIcon\}/,
  );
});

test("search follows the switch, filter and settings end the bar, and the panel is full height with settings in the same spot", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  const controls = layout.slice(layout.indexOf("export function WallControls("), layout.indexOf("export function CreateHeader("));
  assert.match(controls, /\{wall \? <WallMenu kind=\{kind\} \/> : NO_BUTTON\}\s*\{settings \? !open && <SettingsButton \/> : NO_BUTTON\}/);
  const panel = layout.slice(layout.indexOf("export function CreatePanel("));
  assert.match(panel, /marginTop: "calc\(-1\*var\(--create-top\)\)"/);
  assert.match(panel, /paddingTop: "var\(--create-pad\)",\s*paddingRight: `calc\(\$\{HEADER_RIGHT\}\)`,[\s\S]*?<SettingsButton \/>/);
  assert.match(layout, /mr-\[min\(var\(--media-rail-width,376px\),var\(--create-panel-cap,0px\)\)\]/);
  assert.match(layout, /<MediaSwitch[\s\S]*?\/>\s*<\/div>\s*\{!back && <WallSearch kind=\{kind\} onUse=\{onHome\} \/>\}/);
  // Flat, with Chat's own sections, no card around it.
  assert.match(panel, /border-l border-panel-edge bg-panel-surface/);
  assert.doesNotMatch(panel, /rounded-\[/);
  assert.match(readSrc("features/create/panel-parts.tsx"), /<CollapsibleSection/);
  assert.match(readSrc("features/chat/chat-settings-sheet.tsx"), /from "@\/components\/collapsible-section"/);
  assert.match(layout, /const label = open \? "Hide settings" : "Show settings";[\s\S]{0,300}aria-label=\{label\}/);
});

test("the star is round and fills when it is open, and a filter shows in grey like the open tab", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  assert.match(layout, /current === "favorites" && "\[&_path\]:fill-current"/);
  assert.match(layout, /"create-pop w-\[calc\(36px[^"]*justify-center !px-0"/);
  const filter = layout.slice(layout.indexOf("function WallFilter("), layout.indexOf("const HEADER_CIRCLE"));
  assert.doesNotMatch(filter, /control-accent/);
  assert.doesNotMatch(readSrc("components/gallery-strip-parts.tsx"), /control-accent/);
});

test("Video has Create and Train, Train being Images' trainer", () => {
  assert.match(VIDEO, /apart: \{\s*\.\.\.TRAIN_TOOL,\s*blocked: canTrain \? undefined :[\s\S]*?onOpen: \(\) => setPageMode\("train"\),/);
  assert.match(VIDEO, /\{trainMounted && \(\s*<div className=\{pageMode === "train" \? "contents" : "hidden"\}[^>]*>\s*<DiffusionTrainPanel/);
  assert.match(VIDEO, /pageMode === "train" \? \(\s*<TrainBaseSelector/);
  assert.match(
    VIDEO,
    /useImageWorkflowStore\.getState\(\)\.requestDeploy\(args\);\s*void navigateToImages\(\{ to: "\/images" \}\);/,
  );
  assert.match(
    IMAGES,
    /const request = useImageWorkflowStore\.getState\(\)\.takeDeploy\(\);\s*if \(request\) handleDeployAdapter\(request\);/,
  );
  assert.match(
    IMAGES,
    /if \(trainingCompletions > 0\) setLoraRefreshKey\(\(k\) => k \+ 1\);/,
  );
  assert.match(
    STORE,
    /takeDeploy: \(\) => \{\s*const request = get\(\)\.pendingDeploy;\s*if \(request\) set\(\{ pendingDeploy: null \}\);/,
  );
});

test("the sibling link keeps its icon where the square button puts it and trails an arrow", () => {
  assert.match(
    LINK,
    /iconArrow &&\s*"w-auto gap-1\.5 pr-2 pl-\[calc\(\(30px\*var\(--ui-space-scale,1\)-var\(--icon-size\)\)\/2\)\]"/,
  );
  assert.match(
    LINK,
    /\{iconArrow && \(\s*<>[\s\S]{0,200}<span className="hidden min-w-0 truncate text-ui-13 font-medium @\[50rem\]:inline \[\[data-media-header-icons\]_&\]:hidden">\s*\{label\}\s*<\/span>\s*<ArrowRightIcon className="size-3\.5 shrink-0 opacity-60" \/>/,
  );
});

test("Library's empty Images and Videos offer Upload and Generate", () => {
  const library = readSrc("features/library/library-page.tsx");
  assert.match(
    library,
    /images: \["\/images", "library\.empty\.generateImage"\]/,
  );
  assert.match(
    library,
    /if \(tab === "images" \|\| tab === "videos"\) \{[\s\S]{0,200}\{uploadButton\}\s*\{generate\}/,
  );
});

test("Reapply's icon sits at the button's own gap", () => {
  for (const page of [IMAGES, VIDEO]) {
    assert.match(page, /<HugeiconsIcon icon=\{Refresh01Icon\} className="size-4" \/>\s*Reapply/);
  }
});
