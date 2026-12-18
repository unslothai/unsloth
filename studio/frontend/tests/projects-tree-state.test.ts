// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  PROJECT_TREE_STATE_KEY,
  initialOpenIds,
  parseProjectTreeState,
  pruneProjectTreeState,
  readProjectTreeState,
  safeLocalStorage,
  writeProjectTreeState,
} from "../src/features/chat/utils/project-tree-state.ts";

function memoryStorage(initial: Record<string, string> = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (key: string) => map.get(key) ?? null,
    setItem: (key: string, value: string) => void map.set(key, value),
    map,
  };
}

test("missing or malformed state reads as fully closed", () => {
  assert.deepEqual(parseProjectTreeState(null), {
    openProjectIds: [],
    openFolderIds: [],
  });
  assert.deepEqual(parseProjectTreeState("not json"), {
    openProjectIds: [],
    openFolderIds: [],
  });
  assert.deepEqual(parseProjectTreeState('{"openProjectIds":"p1"}'), {
    openProjectIds: [],
    openFolderIds: [],
  });
  assert.deepEqual(parseProjectTreeState("[1,2]"), {
    openProjectIds: [],
    openFolderIds: [],
  });
});

test("ids are deduplicated and non-strings dropped", () => {
  const state = parseProjectTreeState(
    '{"openProjectIds":["p1","p1",2,"","p2"],"openFolderIds":["f1",null]}',
  );
  assert.deepEqual(state, {
    openProjectIds: ["p1", "p2"],
    openFolderIds: ["f1"],
  });
});

test("round-trips through storage", () => {
  const storage = memoryStorage();
  writeProjectTreeState(storage, {
    openProjectIds: ["p1"],
    openFolderIds: ["f9"],
  });
  assert.deepEqual(readProjectTreeState(storage), {
    openProjectIds: ["p1"],
    openFolderIds: ["f9"],
  });
  assert.deepEqual(initialOpenIds(storage, "openProjectIds"), new Set(["p1"]));
  assert.deepEqual(initialOpenIds(storage, "openFolderIds"), new Set(["f9"]));
});

test("throwing storage degrades to closed instead of crashing the page", () => {
  const hostile = {
    getItem: () => {
      throw new Error("denied");
    },
    setItem: () => {
      throw new Error("denied");
    },
  };
  assert.deepEqual(readProjectTreeState(hostile), {
    openProjectIds: [],
    openFolderIds: [],
  });
  writeProjectTreeState(hostile, { openProjectIds: ["p1"], openFolderIds: [] });
});

test("pruning drops ids for deleted projects and folders", () => {
  const pruned = pruneProjectTreeState(
    { openProjectIds: ["alive", "gone"], openFolderIds: ["kept", "deleted"] },
    new Set(["alive"]),
    new Set(["kept"]),
  );
  assert.deepEqual(pruned, {
    openProjectIds: ["alive"],
    openFolderIds: ["kept"],
  });
});

test("storage key is namespaced", () => {
  assert.equal(PROJECT_TREE_STATE_KEY, "unsloth:projects-page-tree-state");
});

test("safeLocalStorage survives a throwing storage getter", () => {
  const hadWindow = "window" in globalThis;
  const prev = (globalThis as { window?: unknown }).window;
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    get() {
      throw new Error("denied");
    },
  });
  try {
    assert.equal(safeLocalStorage(), null);
  } finally {
    if (hadWindow) {
      Object.defineProperty(globalThis, "window", {
        configurable: true,
        value: prev,
      });
    } else {
      Reflect.deleteProperty(globalThis, "window");
    }
  }
});
