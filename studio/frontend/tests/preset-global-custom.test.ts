import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const SHEET_PATH = path.resolve(
  import.meta.dirname,
  "../src/features/chat/chat-settings-sheet.tsx",
);

test("custom presets default to global prompt/sampling settings without per-model loadConfig", () => {
  const src = fs.readFileSync(SHEET_PATH, "utf8");
  assert.match(
    src,
    /const \[includeLoadConfigInPreset, setIncludeLoadConfigInPreset\] = useState\(false\);/,
  );
  assert.match(
    src,
    /const loadConfig = includeLoadConfigInPreset\s*\?\s*capturePresetLoadConfig\(\)\s*:\s*undefined;/,
  );
});
