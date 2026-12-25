// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  DEFAULT_CUSTOMIZATION,
  type SidebarNavItemPref,
  migrateAppearanceMenuDefault,
  migrateShippedSidebarNavDefault,
  sanitizeCustomization,
} from "../src/features/settings/stores/appearance-custom-store.ts";

import { readSrcAsync } from "./helpers/kit.ts";

const shippedLayouts: SidebarNavItemPref[][] = [
  [
    { id: "projects", pinned: true },
    { id: "hub", pinned: true },
    { id: "images", pinned: true },
    { id: "train", pinned: true },
    { id: "video", pinned: false },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
  ],
  [
    { id: "projects", pinned: true },
    { id: "hub", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: true },
    { id: "train", pinned: true },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
  ],
  [
    { id: "hub", pinned: true },
    { id: "projects", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: true },
    { id: "train", pinned: true },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
  ],
  [
    { id: "hub", pinned: true },
    { id: "projects", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: false },
    { id: "train", pinned: true },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
    { id: "api", pinned: false },
  ],
  [
    { id: "hub", pinned: true },
    { id: "projects", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: false },
    { id: "audio", pinned: false },
    { id: "train", pinned: true },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
    { id: "api", pinned: false },
  ],
  [
    { id: "hub", pinned: true },
    { id: "projects", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: true },
    { id: "audio", pinned: false },
    { id: "train", pinned: true },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
    { id: "api", pinned: false },
  ],
  [
    { id: "hub", pinned: true },
    { id: "projects", pinned: true },
    { id: "library", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: false },
    { id: "audio", pinned: false },
    { id: "train", pinned: true },
    { id: "recipes", pinned: false },
    { id: "export", pinned: false },
    { id: "api", pinned: false },
  ],
];

test("every previously shipped sidebar adopts the current default", () => {
  for (const sidebarNav of shippedLayouts) {
    const customization = sanitizeCustomization({ sidebarNav });
    assert.deepEqual(
      migrateShippedSidebarNavDefault(customization, 4, 10).sidebarNav,
      DEFAULT_CUSTOMIZATION.sidebarNav,
    );
  }
});

test("the untouched pre-Audio version-5 sidebar adopts the Audio-aware default", () => {
  const customization = sanitizeCustomization({
    sidebarNav: shippedLayouts[3],
  });
  assert.deepEqual(
    migrateShippedSidebarNavDefault(customization, 5, 10).sidebarNav,
    DEFAULT_CUSTOMIZATION.sidebarNav,
  );
});

test("a customized version-5 sidebar keeps its order and only gains the rows added since", () => {
  const customizedV5: SidebarNavItemPref[] = [
    { id: "projects", pinned: true },
    { id: "hub", pinned: true },
    { id: "train", pinned: true },
    { id: "images", pinned: true },
    { id: "video", pinned: false },
    { id: "recipes", pinned: true },
    { id: "export", pinned: false },
    { id: "api", pinned: false },
  ];
  const customization = sanitizeCustomization({ sidebarNav: customizedV5 });

  assert.strictEqual(
    migrateShippedSidebarNavDefault(customization, 5, 10),
    customization,
  );
  assert.deepEqual(
    customization.sidebarNav.map((item) => item.id),
    [...customizedV5.map((item) => item.id), "library", "audio", "notebooks", "tasks", "translate", "characters", "monitor", "assistants"],
  );
  assert.equal(customization.sidebarNav.find((item) => item.id === "audio")?.pinned, false);
  assert.equal(customization.sidebarNav.find((item) => item.id === "notebooks")?.pinned, true);
});

test("a user-arranged sidebar survives the migration", () => {
  const customization = sanitizeCustomization({
    sidebarNav: DEFAULT_CUSTOMIZATION.sidebarNav.map((item) =>
      item.id === "recipes" ? { ...item, pinned: true } : item,
    ),
  });
  assert.strictEqual(
    migrateShippedSidebarNavDefault(customization, 4, 10),
    customization,
  );
});

test("an install sitting on the version-6 default adopts the current layout", () => {
  const customization = sanitizeCustomization({ sidebarNav: shippedLayouts[4] });
  const migrated = migrateShippedSidebarNavDefault(customization, 6, 10);
  assert.deepEqual(migrated.sidebarNav, DEFAULT_CUSTOMIZATION.sidebarNav);
  const ids = migrated.sidebarNav.filter((item) => item.pinned).map((i) => i.id);
  assert.deepEqual(ids, ["hub", "projects", "library", "images", "train", "notebooks"]);
});

test("an install sitting on the version-7 default gains Library and moves Video to More", () => {
  const customization = sanitizeCustomization({ sidebarNav: shippedLayouts[5] });
  const migrated = migrateShippedSidebarNavDefault(customization, 7, 10);
  assert.deepEqual(migrated.sidebarNav, DEFAULT_CUSTOMIZATION.sidebarNav);
  assert.deepEqual(
    migrated.sidebarNav.slice(0, 3).map((item) => item.id),
    ["hub", "projects", "library"],
  );
  assert.equal(migrated.sidebarNav.find((item) => item.id === "video")?.pinned, false);
});

test("an install sitting on the version-8 default gains Notebooks under Train", () => {
  const customization = sanitizeCustomization({ sidebarNav: shippedLayouts[6] });
  const migrated = migrateShippedSidebarNavDefault(customization, 8, 10);
  assert.deepEqual(migrated.sidebarNav, DEFAULT_CUSTOMIZATION.sidebarNav);
  assert.deepEqual(migrated.sidebarNavAuto, ["projects"]);
  const ids = migrated.sidebarNav.map((item) => item.id);
  assert.equal(ids.indexOf("notebooks"), ids.indexOf("train") + 1);
});

test("an install sitting on the version-9 default gains Notebooks under Train", () => {
  const v9 = DEFAULT_CUSTOMIZATION.sidebarNav.filter((item) => item.id !== "notebooks");
  const customization = sanitizeCustomization({ sidebarNav: v9 });
  const migrated = migrateShippedSidebarNavDefault(customization, 9, 10);
  assert.deepEqual(migrated.sidebarNav, DEFAULT_CUSTOMIZATION.sidebarNav);
  const ids = migrated.sidebarNav.map((item) => item.id);
  assert.equal(ids.indexOf("notebooks"), ids.indexOf("train") + 1);
});

test("a shipped-looking layout chosen after migration is preserved", () => {
  const customization = sanitizeCustomization({
    sidebarNav: shippedLayouts[2],
  });
  assert.strictEqual(
    migrateShippedSidebarNavDefault(customization, 10, 10),
    customization,
  );
});

/** The sync module uses path aliases, so read its constant rather than import it. */
async function personalizationVersion(): Promise<number> {
  const source = await readSrcAsync("features/profile/hooks/use-personalization-sync.ts");
  const match = /PERSONALIZATION_VERSION = (\d+)/.exec(source);
  assert.ok(match, "no PERSONALIZATION_VERSION in the sync module");
  return Number(match[1]);
}

test("a synced profile picks the layout change up too", async () => {
  // Remote hydration replaces the store, so PERSONALIZATION_VERSION must move with the layout.
  const stored = sanitizeCustomization({ sidebarNav: shippedLayouts[5] });
  const migrated = migrateShippedSidebarNavDefault(
    stored,
    4,
    await personalizationVersion(),
  );
  assert.deepEqual(migrated.sidebarNav, DEFAULT_CUSTOMIZATION.sidebarNav);
});

test("Appearance joins the account menu once, then a hidden one stays hidden", async () => {
  const hidden = sanitizeCustomization({ sidebarMenu: [{ id: "appearance", visible: false }] });
  const visible = (c: typeof hidden) => c.sidebarMenu.find((item) => item.id === "appearance")?.visible;
  assert.equal(visible(DEFAULT_CUSTOMIZATION), true);
  assert.equal(visible(migrateAppearanceMenuDefault(hidden, 8, 9)), true);
  assert.equal(visible(migrateAppearanceMenuDefault(hidden, 9, 9)), false);
  const version = await personalizationVersion();
  assert.equal(visible(migrateAppearanceMenuDefault(hidden, version - 1, version)), true);
  assert.equal(visible(migrateAppearanceMenuDefault(hidden, version, version)), false);
});

const V9_LAYOUT = sanitizeCustomization({
  sidebarNav: ["hub", "projects", "library", "images", "video", "audio", "train", "recipes", "export", "api"].map((id) => ({
    id,
    pinned: ["hub", "projects", "library", "images", "train"].includes(id),
  })),
}).sidebarNav;

test("an untouched sidebar takes the new More order, and keeps a choice made for Projects", () => {
  for (const auto of [["projects"], []]) {
    const stored = sanitizeCustomization({ sidebarNav: V9_LAYOUT, sidebarNavAuto: auto });
    const migrated = migrateShippedSidebarNavDefault(stored, 9, 10);
    assert.deepEqual(migrated.sidebarNav, DEFAULT_CUSTOMIZATION.sidebarNav);
    assert.deepEqual(migrated.sidebarNavAuto, auto);
  }
});

test("an arranged sidebar keeps every row it had", () => {
  const arranged = V9_LAYOUT.map((item) => (item.id === "video" ? { ...item, pinned: true } : item));
  const stored = sanitizeCustomization({ sidebarNav: arranged, sidebarNavAuto: ["projects"] });
  const migrated = migrateShippedSidebarNavDefault(stored, 9, 10);
  assert.deepEqual(migrated.sidebarNav, arranged);
  assert.deepEqual(migrated.sidebarNavAuto, ["projects"]);
});
