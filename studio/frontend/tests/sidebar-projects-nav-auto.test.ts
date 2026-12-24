// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { installLocalStorageFake, readSrcAsync } from "./helpers/kit.ts";

installLocalStorageFake();

const {
  DEFAULT_CUSTOMIZATION,
  sanitizeCustomization,
  sidebarNavAutoAfterChoice,
  sidebarNavItemAt,
  sidebarNavRowPlace,
} = await import("../src/features/settings/stores/appearance-custom-store.ts");

const PROJECTS = { id: "projects", pinned: true } as const;

const OFF = { projectsSection: "off", trainAvailable: true } as const;
const SHOWN = { ...OFF, projectsSection: "shown" } as const;
const AWAY = { ...OFF, projectsSection: "away" } as const;
const NO_TRAIN = { ...OFF, trainAvailable: false } as const;

test("the Projects row stands down only while its section is on", () => {
  assert.equal(sidebarNavRowPlace(PROJECTS, ["projects"], SHOWN), "hidden");
  assert.equal(sidebarNavRowPlace(PROJECTS, ["projects"], OFF), "sidebar");
  assert.equal(
    sidebarNavRowPlace(PROJECTS, ["projects"], AWAY),
    "more",
    "on Train nothing else in the sidebar leads to Projects",
  );
});

test("Recipes sits on the Train page, and in More where there is no Train page", () => {
  const recipes = { id: "recipes", pinned: false } as const;
  assert.equal(sidebarNavRowPlace(recipes, ["recipes"], OFF), "hidden");
  assert.equal(sidebarNavRowPlace(recipes, ["recipes"], NO_TRAIN), "more");
  assert.equal(sidebarNavRowPlace(recipes, [], OFF), "more", "an arranged sidebar keeps its row");
});

test("a choice in Customize sidebar outlives the rule", () => {
  const decided = sidebarNavAutoAfterChoice(["projects", "recipes"], "projects");
  assert.deepEqual(decided, ["recipes"]);
  for (const place of ["sidebar", "more", "hidden"] as const) {
    const item = sidebarNavItemAt("projects", place);
    assert.equal(sidebarNavRowPlace(item, decided, SHOWN), place);
    assert.equal(sidebarNavRowPlace(item, decided, OFF), place);
  }
});

test("only Projects and Recipes have a rule; every other row reads its own pref", () => {
  for (const id of ["hub", "images", "train", "api"] as const) {
    for (const context of [OFF, SHOWN, AWAY, NO_TRAIN]) {
      assert.equal(
        sidebarNavRowPlace({ id, pinned: true }, ["projects", "recipes"], context),
        "sidebar",
      );
    }
  }
  const sanitized = sanitizeCustomization({
    sidebarNavAuto: ["projects", "train", "nonsense"],
  });
  assert.deepEqual(sanitized.sidebarNavAuto, ["projects"]);
});

test("the shipped More menu holds seven pages", () => {
  const places = DEFAULT_CUSTOMIZATION.sidebarNav.map((item) => [
    item.id,
    sidebarNavRowPlace(item, DEFAULT_CUSTOMIZATION.sidebarNavAuto, SHOWN),
  ]);
  const at = (place: string) => places.filter(([, p]) => p === place).map(([id]) => id);
  assert.deepEqual(at("sidebar"), ["hub", "library", "images", "train"]);
  assert.deepEqual(at("more"), ["video", "audio", "export", "api", "tasks", "translate", "characters"]);
  assert.deepEqual(at("hidden"), ["projects", "recipes", "monitor", "assistants"]);
});

test("an install that never chose gets the rule, one that chose keeps its choice", () => {
  assert.deepEqual(sanitizeCustomization({}).sidebarNavAuto, ["projects", "recipes"]);
  assert.deepEqual(DEFAULT_CUSTOMIZATION.sidebarNavAuto, ["projects", "recipes"]);
  assert.deepEqual(
    sanitizeCustomization({ sidebarNav: [...DEFAULT_CUSTOMIZATION.sidebarNav] })
      .sidebarNavAuto,
    ["projects", "recipes"],
  );
  const unpinned = sanitizeCustomization({
    sidebarNav: DEFAULT_CUSTOMIZATION.sidebarNav.map((entry) =>
      entry.id === "projects" ? { ...entry, pinned: false } : entry,
    ),
  });
  assert.deepEqual(unpinned.sidebarNavAuto, []);
  assert.equal(
    sidebarNavRowPlace(
      unpinned.sidebarNav.find((entry) => entry.id === "projects")!,
      unpinned.sidebarNavAuto,
      OFF,
    ),
    "more",
    "an upgrade pinned a row the user had put away",
  );
  const reordered = sanitizeCustomization({
    sidebarNav: [
      { id: "train", pinned: true },
      ...DEFAULT_CUSTOMIZATION.sidebarNav.filter((entry) => entry.id !== "train"),
    ],
  });
  assert.deepEqual(reordered.sidebarNavAuto, []);
  assert.deepEqual(sanitizeCustomization({ sidebarNavAuto: [] }).sidebarNavAuto, []);
});

// The rail hides folder sections in CSS without unmounting, so the row must stay there.
test("the rail keeps the Projects row, since the section is hidden there", async () => {
  const sidebar = await readSrcAsync("components/app-sidebar.tsx");
  assert.match(
    sidebar,
    /const projectsSectionShowing =\n\s*projectsSectionConfigured && \(isMobile \|\| sidebarState !== "collapsed"\);/,
  );
  assert.match(sidebar, /if \(!projectsSectionRendered\) return null;/);
  assert.match(
    sidebar,
    /if \(!projectsSectionRendered\) return null;\n[\s\S]{0,400}?group-data-\[collapsible=icon\]:hidden/,
  );
});

// Pinned folder ids are not in the Projects list, so range-select uses the row's own list.
test("folders range-select within the list the row is in", async () => {
  const sidebar = await readSrcAsync("components/app-sidebar.tsx");
  assert.match(
    sidebar,
    /function handleProjectSelectionClick\(\n\s*event: React\.MouseEvent,\n\s*projectId: string,\n(?:\s*\/\/[^\n]*\n)*\s*orderedIds: string\[\],/,
  );
  assert.match(
    sidebar,
    /const sameList = anchorId !== null && orderedIds\.includes\(anchorId\);/,
  );
  assert.match(sidebar, /rangeBetween\(orderedIds, anchorId, projectId\)/);
  assert.match(
    sidebar,
    /handleProjectSelectionClick\(\n\s*event,\n\s*project\.id,\n\s*order\.selectionIds \?\? order\.orderedIds,\n\s*\)/,
  );
  const handler = sidebar.slice(
    sidebar.indexOf("function handleProjectSelectionClick("),
    sidebar.indexOf("function selectProjectForContextMenu("),
  );
  assert.ok(!handler.includes("projectRowIds"), "the handler still reads projectRowIds");
});

test("the sidebar and the customizer resolve the row the same way", async () => {
  const sidebar = await readSrcAsync("components/app-sidebar.tsx");
  const customizer = await readSrcAsync(
    "features/settings/components/sidebar-nav-customizer.tsx",
  );
  assert.match(
    sidebar,
    /sidebarNavRowPlace\(item, sidebarNavAuto, \{\s*projectsSection,\s*trainAvailable: !trainBlocked,\s*\}\)/,
  );
  assert.match(
    sidebar,
    /placeNavRows\(\s*sidebarNav\.map\(\(item\) => \(\{ id: item\.id, place: navRowPlace\(item\) \}\)\),/,
  );
  assert.match(customizer, /sidebarNavRowPlace\(item, sidebarNavAuto, context\)/);
  assert.match(customizer, /value=\{place\}/);
  assert.match(
    customizer,
    /sidebarNavAuto: sidebarNavAutoAfterChoice\(sidebarNavAuto, item\.id\)/,
  );
});

test("a route that borrows the section does not bring the row back", async () => {
  const sidebar = await readSrcAsync("components/app-sidebar.tsx");
  assert.match(
    sidebar,
    /const projectsSectionConfigured =\n\s*organizeBy === "project" &&\n\s*!projectsSectionHidden &&\n\s*\(projects\.length > 0 \|\| projectsLoaded\);/,
  );
  assert.match(
    sidebar,
    /const projectsSectionRendered =\n\s*!isStudioRoute && !showTrainingRecents && projectsSectionConfigured;/,
  );
  const showing = sidebar.slice(
    sidebar.indexOf("const projectsSectionShowing ="),
    sidebar.indexOf("const chatSort ="),
  );
  for (const route of ["isStudioRoute", "showTrainingRecents"]) {
    assert.ok(
      !showing.includes(route),
      `the row still reads ${route}`,
    );
  }
});

test("the customizer reads the setting the same way", async () => {
  const customizer = await readSrcAsync(
    "features/settings/components/sidebar-nav-customizer.tsx",
  );
  assert.match(
    customizer,
    /const projectsSectionShowing =\n\s*organizeBy === "project" && !sectionHidden && \(projects\.length > 0 \|\| hasLoaded\);/,
  );
});
