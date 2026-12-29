// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { LibraryItem } from "../src/features/library/api.ts";
import type { LibraryFilters } from "../src/features/library/filters.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

registerBundlerResolver();
const filtersModule = await import("../src/features/library/filters.ts");
const { EMPTY_FILTERS, filtersActive, matchesFilters } = filtersModule;

function item(id: string, patch: Partial<LibraryItem> = {}): LibraryItem {
  return {
    id,
    name: `${id}.png`,
    source: "generated",
    contentType: "image/png",
    sizeBytes: 1,
    createdAt: 1,
    updatedAt: 1,
    fileUrl: `/files/${id}`,
    threadId: null,
    threadTitle: null,
    textOnly: false,
    favorite: false,
    folderId: null,
    openedAt: null,
    model: null,
    ...patch,
  };
}

const items = [
  item("loose"),
  item("filed", { folderId: "folder" }),
  item("nested", { folderId: "subfolder" }),
  item("uploaded", { source: "uploaded" }),
  item("document", { name: "notes.txt", contentType: "text/plain" }),
];
const unfiled: LibraryFilters = { ...EMPTY_FILTERS, unfiledOnly: true };
const visible = (filters: LibraryFilters, typesApply = true) =>
  items
    .filter((entry) => matchesFilters(entry, filters, typesApply))
    .map((entry) => entry.id);

test("the default includes filed items; unfiled-only excludes folders at any depth", () => {
  assert.deepEqual(
    visible(EMPTY_FILTERS),
    items.map((entry) => entry.id),
  );
  assert.deepEqual(visible(unfiled), ["loose", "uploaded", "document"]);
  // Category tabs ignore file-type filters, but must still honor the folder filter.
  assert.deepEqual(visible(unfiled, false), ["loose", "uploaded", "document"]);
  assert.equal(filtersActive(unfiled), true);
  assert.equal(filtersActive(EMPTY_FILTERS), false);
});

test("unfiled-only intersects the existing source and type filters", () => {
  assert.deepEqual(
    visible({
      ...unfiled,
      sources: new Set(["generated"]),
      types: new Set(["images"]),
    }),
    ["loose"],
  );
  assert.deepEqual(visible({ ...unfiled, sources: new Set(["uploaded"]) }), [
    "uploaded",
  ]);
});

test("unfiled-only intersects audio workflows without changing the items", () => {
  const audio = {
    workflow: "speak",
    role: "output",
    groupId: null,
    durationS: 1,
    model: "tts",
    mode: null,
    variation: null,
  };
  const clips = [
    item("speech", { contentType: "audio/wav", audio }),
    item("filed-speech", {
      contentType: "audio/wav",
      audio,
      folderId: "folder",
    }),
    item("music", {
      contentType: "audio/wav",
      audio: { ...audio, workflow: "music" },
    }),
  ];
  const before = structuredClone(clips);
  const filters = { ...unfiled, workflows: new Set(["speak"]) };
  assert.deepEqual(
    clips
      .filter((entry) => matchesFilters(entry, filters, false))
      .map((entry) => entry.id),
    ["speech"],
  );
  assert.deepEqual(clips, before);
});

test("moving an item into a folder hides it; moving it back makes it visible again", () => {
  const entry = item("move-me");
  assert.equal(matchesFilters(entry, unfiled, true), true);
  entry.folderId = "subfolder";
  assert.equal(matchesFilters(entry, unfiled, true), false);
  assert.equal(matchesFilters(entry, EMPTY_FILTERS, true), true);
  entry.folderId = null;
  assert.equal(matchesFilters(entry, unfiled, true), true);
});

const components = new Proxy({}, { get: (_target, name) => String(name) });
const { LibraryToolbar } = loadWithStubs<
  typeof import("../src/features/library/components/library-toolbar.tsx")
>(
  new URL(
    "../src/features/library/components/library-toolbar.tsx",
    import.meta.url,
  ),
  {
    "react/jsx-runtime": stubJsxRuntime(),
    "@/components/ui/dropdown-menu": components,
    "@/components/ui/tooltip": components,
    "@hugeicons/core-free-icons": components,
    "@hugeicons/react": components,
    "@/lib/folder-icons": components,
    "@/lib/chevron-icons": components,
    "@/lib/hugeicons-derived": components,
    "@/lib/sort-icon": components,
    "@/lib/tick-icon": components,
    "@/lib/utils": {
      cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
    },
    "@/i18n": { useT: () => (key: string) => key },
    "../filters": filtersModule,
    "../settings-store": {
      useLibrarySettingsStore: Object.assign(
        (pick: (state: { plainAudioArt: boolean }) => unknown) =>
          pick({ plainAudioArt: false }),
        { getState: () => ({ set: () => undefined }) },
      ),
    },
  },
);

function elements(node: unknown): StubElement[] {
  if (Array.isArray(node)) {
    return node.flatMap(elements);
  }
  if (!node || typeof node !== "object" || !("props" in node)) {
    return [];
  }
  const element = node as StubElement;
  if (typeof element.type === "function") {
    return elements(element.type(element.props));
  }
  return [element, ...elements(element.props.children)];
}

test("the toolbar toggles unfiled-only, preserves other filters and clears all filters", () => {
  let filters: LibraryFilters = {
    ...EMPTY_FILTERS,
    sources: new Set(["uploaded"]),
  };
  const noop = () => undefined;
  const render = (filterMode: "all" | "source" | "none") =>
    elements(
      LibraryToolbar({
        filters,
        onFiltersChange: (next) => {
          filters = next;
        },
        filterMode,
        view: "grid",
        onViewChange: noop,
        search: "",
        onSearchChange: noop,
        searchPlaceholder: "Search",
        onNew: noop,
        onSettings: noop,
      }),
    );
  for (const mode of ["all", "source"] as const) {
    const toggle = render(mode).find(
      (entry) => entry.type === "DropdownMenuCheckboxItem",
    );
    assert.ok(toggle);
    assert.equal(toggle.props.checked, false);
    (toggle.props.onCheckedChange as (checked: boolean) => void)(true);
    assert.equal(filters.unfiledOnly, true);
    assert.deepEqual([...filters.sources], ["uploaded"]);
    const checked = render(mode).find(
      (entry) => entry.type === "DropdownMenuCheckboxItem",
    );
    assert.ok(checked);
    assert.equal(checked.props.checked, true);
    (checked.props.onCheckedChange as (checked: boolean) => void)(false);
  }
  assert.equal(
    render("none").some((entry) => entry.type === "DropdownMenuCheckboxItem"),
    false,
  );
  filters = { ...unfiled, sources: new Set(["uploaded"]) };
  const clear = render("all").find(
    (entry) =>
      entry.type === "DropdownMenuItem" &&
      elements(entry.props.children).some(
        (child) => child.props.children === "library.toolbar.clearFilters",
      ),
  );
  assert.ok(clear);
  (clear.props.onSelect as () => void)();
  assert.equal(filtersActive(filters), false);
  assert.deepEqual(
    visible(filters),
    items.map((entry) => entry.id),
  );
});
