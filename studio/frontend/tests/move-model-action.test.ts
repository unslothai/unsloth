// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const DIALOG_URL = new URL(
  "../src/features/hub/catalog/move-model-dialog.tsx",
  import.meta.url,
);

type DialogModule = {
  eligibleMoveDestinations: (
    sourcePath: string,
    folders: ReadonlyArray<{ path: string; label?: string; status?: string }>,
  ) => Array<{ path: string; label: string }>;
};

const { eligibleMoveDestinations } = loadWithStubs<DialogModule>(DIALOG_URL, {
  react: {
    useEffect: () => undefined,
    useMemo: (fn: () => unknown) => fn(),
    useState: (init: unknown) => [init, () => undefined],
  },
  "react/jsx-runtime": stubJsxRuntime(),
  "@/components/ui/button": { Button: "Button" },
  "@/components/ui/checkbox": { Checkbox: "Checkbox" },
  "@/components/ui/dialog": {
    Dialog: "Dialog",
    DialogContent: "DialogContent",
    DialogDescription: "DialogDescription",
    DialogFooter: "DialogFooter",
    DialogHeader: "DialogHeader",
    DialogTitle: "DialogTitle",
  },
  "@/components/ui/select": {
    Select: "Select",
    SelectContent: "SelectContent",
    SelectItem: "SelectItem",
    SelectTrigger: "SelectTrigger",
    SelectValue: "SelectValue",
  },
  "@/components/ui/spinner": { Spinner: "Spinner" },
  "@/lib/toast": { toast: { success: () => undefined, error: () => undefined } },
  "../inventory/api": {
    getModelsFolder: async () => "",
    moveLocalModel: async () => ({ status: "moved", source_path: "", destination_path: "" }),
  },
  "../inventory/scan-folders-store": {
    useScanFolders: () => ({ folders: [], loaded: false, loading: false, error: null }),
  },
});

function readSource(relativePath: string): string {
  return readFileSync(
    fileURLToPath(new URL(relativePath, import.meta.url)),
    "utf8",
  ).replace(/\r\n/g, "\n");
}

test("eligibleMoveDestinations excludes current container, HF root of snapshots, duplicates, and unreadable folders", () => {
  const folders = [
    { path: "/models/a", status: "ok" },
    { path: "/models/a/", status: "ok" },
    { path: "/models/b", status: "ok" },
    { path: "/models/b", label: "Custom B", status: "ok" },
    { path: "/models/missing", status: "missing" },
    { path: "/models/denied", status: "permission_denied" },
    { path: "/models/unreadable", status: "unreadable" },
    { path: "/models/c", status: "slow" },
  ];

  assert.deepEqual(
    eligibleMoveDestinations("/models/a/llama-Q4.gguf", folders),
    [
      { path: "/models/b", label: "b" },
      { path: "/models/c", label: "c" },
    ],
  );

  // HF snapshot path excludes the owning hub root (/hf/hub), not snapshots/rev.
  assert.deepEqual(
    eligibleMoveDestinations(
      "/hf/hub/models--org--demo/snapshots/abc123",
      [
        { path: "/hf/hub", label: "Hugging Face cache" },
        { path: "/models/custom", status: "ok" },
      ],
    ),
    [{ path: "/models/custom", label: "custom" }],
  );
});

test("eligibleMoveDestinations normalizes Windows and POSIX separators consistently", () => {
  const result = eligibleMoveDestinations("C:\\Models\\One\\model.gguf", [
    { path: "c:/models/one" },
    { path: "D:\\Models\\Two\\" },
  ]);
  assert.deepEqual(result, [{ path: "D:\\Models\\Two\\", label: "Two" }]);
});

test("hub move API and catalog surfaces wire Move to folder and /api/hub/local/move", () => {
  const api = readSource("../src/features/hub/inventory/api.ts");
  const dialog = readSource("../src/features/hub/catalog/move-model-dialog.tsx");
  const card = readSource("../src/features/hub/catalog/local-on-device-card.tsx");
  const rows = readSource("../src/features/hub/catalog/models-catalog-rows.tsx");

  assert.match(api, /authFetch\("\/api\/hub\/local\/move"/);
  assert.match(dialog, /Leave a symlink in the original folder/);
  assert.match(card, /<MoveModelDialog\b/);
  assert.match(rows, /Move to folder…/);
  assert.match(rows, /<MoveModelDialog\b/);
});
