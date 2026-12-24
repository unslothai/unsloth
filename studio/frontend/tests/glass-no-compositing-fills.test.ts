// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// WebKitGTK without compositing never draws a backdrop-filter, so Glass there takes dense fills (#23920).

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, readText } from "./helpers/kit.ts";

const CSS = readSrc("index.css").replace(/\/\*[\s\S]*?\*\//g, "");
const MAIN_RS = readText("../../src-tauri/src/main.rs");

const rules = [...CSS.matchAll(/([^{}@;]+)\{([^{}]*)\}/g)].map((m) => ({
  selector: m[1].trim().replace(/\s+/g, " "),
  body: m[2],
}));
const NO_COMP = "html[data-glass].webkit-no-compositing";
const MENUS_ON = "html[data-glass][data-glass-menus].webkit-no-compositing";
const noComp = rules.filter((r) => r.selector.startsWith(NO_COMP) || r.selector.startsWith(MENUS_ON));
const bodyOf = (part: string) =>
  noComp.filter((r) => r.selector.includes(part)).map((r) => r.body).join("\n");

const MENUS =
  ':is([data-slot$="menu-content"], [data-slot$="menu-sub-content"], [data-slot="select-content"], [data-slot="combobox-content"], [data-slot="popover-content"], [data-slot="hover-card-content"], .menu-soft-surface, .menu-soft-surface-up, .dropdown-surface)';

test("without compositing the sidebar, composer, menu and dialog glass fills are dense at any strength", () => {
  const root = noComp.find((r) => r.selector === NO_COMP)?.body ?? "";
  assert.match(root, /--glass-read-floor:\s*96%\s*!important/);
  // Beats the inline --glass-opacity the strength slider writes on <html>.
  assert.match(root, /--glass-opacity:\s*1\s*!important/);
  // The user's bubble and code blocks also scale their fill by --glass-on, which is 0 at strength 0%.
  assert.match(root, /--glass-on:\s*1\s*!important/);
  const fill = (selectorEnd: string, prop: string) => {
    const r = rules.find(
      (x) => x.selector.startsWith("html[data-glass]") && x.selector.endsWith(selectorEnd) && x.body.includes(`${prop}:`),
    );
    assert.ok(r, selectorEnd);
    return new RegExp(`${prop}:([^;]*)`).exec(r.body)?.[1] ?? "";
  };
  assert.match(fill("html[data-glass]", "--glass-pane-floor"), /var\(--glass-read-floor/);
  assert.match(fill('[data-slot="sidebar-inner"]', "background-color"), /var\(--glass-pane-floor\)/);
  assert.match(fill("html[data-glass]", "--glass-menu-fill"), /var\(--glass-read-floor/);
  assert.match(fill(":is(.unsloth-composer-surface, .unsloth-files-panel)", "background-color"), /var\(--glass-read-floor/);
  assert.match(fill('html[data-glass][data-glass-menus] [data-slot="dialog-content"]', "background-color"), /var\(--glass-read-floor/);
});

test("menus, their sticky bars, Run settings bars and tooltips get opaque fills", () => {
  assert.match(
    noComp.find((r) => r.selector === `${MENUS_ON} ${MENUS}`)?.body ?? "",
    /--glass-menu-fill:\s*color-mix\(in srgb, var\(--glass-page-popover\) 96%, transparent\)\s*!important/,
  );
  assert.match(
    noComp.find((r) => r.selector === `${NO_COMP} ${MENUS} .sticky`)?.body ?? "",
    /background-color:\s*var\(--glass-page-popover\)\s*!important/,
  );
  assert.match(bodyOf('[data-slot="dialog-content"] .sticky'), /background-color:[^;]*--glass-page-bg[^;]*!important/);
  assert.match(
    bodyOf(".composer-run-settings :is([data-config-header-row], [data-pinned-footer])::before"),
    /background:\s*color-mix\(in srgb, var\(--glass-page-popover\) 96%, transparent\)/,
  );
  assert.match(bodyOf(":is(.tooltip-compact, .tooltip-rich)"), /background-color:\s*var\(--tooltip-bg\)\s*!important/);
});

test("the shell reports compositing off from the variable too, not only from the policy", () => {
  assert.match(
    MAIN_RS,
    /if !linux_webkit::smooth_scrolling_enabled\(policy_never\) \{\s*settings\.set_enable_smooth_scrolling\(false\);\s*launch\.note_compositing_off\(\);\s*\}/,
  );
  assert.doesNotMatch(MAIN_RS, /if policy_never \{\s*launch\.note_compositing_off\(\);/);
});
