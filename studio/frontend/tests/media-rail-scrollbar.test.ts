// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the media settings scroll as Chat's run settings do, the scrollbar's room always kept", () => {
  for (const file of ["features/create/create-layout.tsx", "features/chat/chat-settings-sheet.tsx"]) {
    assert.match(readSrc(file), /"run-settings-scroll panel-scroll-fade [^"]*overflow-y-auto"/, file);
  }
  assert.match(readSrc("index.css"), /\.run-settings-scroll \{\s*scrollbar-gutter: stable;/);
  assert.match(readSrc("features/create/create-layout.tsx"), /CREATE_PANEL_BODY = `[^`]*overflow-x-hidden/);
  for (const page of ["images/images-page.tsx", "video/video-page.tsx", "audio/audio-page.tsx"]) {
    assert.match(readSrc(`features/${page}`), /className=\{(?:cn\()?CREATE_PANEL_BODY/, page);
  }
});

test("the classic scrollbar's width is published, and cleared for overlay scrollbars", () => {
  const lib = readSrc("lib/overlay-scrollbar.ts");
  assert.match(lib, /const classic = probe\.offsetWidth - probe\.clientWidth;/);
  assert.match(
    lib,
    /if \(classic > 0\) \{\s*root\.style\.setProperty\(CLASSIC_SCROLLBAR_WIDTH_VAR, `\$\{classic\}px`\);\s*\} else \{\s*root\.style\.removeProperty\(CLASSIC_SCROLLBAR_WIDTH_VAR\);/,
  );
});
