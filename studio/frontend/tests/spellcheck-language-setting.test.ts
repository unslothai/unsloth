// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  SPELLCHECK_LANGUAGES,
  type SpellCheckLanguageStatus,
  rememberSystemLanguages,
  spellCheckLanguageOptions,
} from "../src/features/settings/api/spellcheck-language.ts";
import * as systemLanguages from "../src/i18n/system-languages.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { store } = installLocalStorageFake();
const KEY = systemLanguages.SYSTEM_LANGUAGES_STORAGE_KEY;
const STATUS: SpellCheckLanguageStatus = {
  language: "en-US",
  configurable: true,
  restartRequired: true,
  systemLanguages: ["de-DE", "en-US"],
};

test("the api calls the desktop commands by name", async () => {
  const calls: unknown[] = [];
  const api = loadWithStubs<
    typeof import("../src/features/settings/api/spellcheck-language.ts")
  >(new URL("../src/features/settings/api/spellcheck-language.ts", import.meta.url), {
    "@tauri-apps/api/core": {
      invoke: async (...call: unknown[]) => (calls.push(call), STATUS),
    },
    "../../../i18n/system-languages.ts": systemLanguages,
  });
  assert.deepEqual(await api.loadSpellCheckLanguage(), STATUS);
  await api.updateSpellCheckLanguage(null);
  assert.deepEqual(calls, [
    ["get_spellcheck_language"],
    ["set_spellcheck_language", { language: null }],
  ]);
});

test("the OS languages are kept while a picked language replaces the navigator's", () => {
  rememberSystemLanguages(STATUS);
  assert.equal(store.get(KEY), '["de-DE","en-US"]');
  // Going back to the system language still waits for the restart.
  rememberSystemLanguages({ ...STATUS, language: null });
  assert.equal(store.get(KEY), '["de-DE","en-US"]');

  const target = { language: "en-US", languages: ["en-US"] };
  systemLanguages.installSystemLanguages(target as unknown as Navigator);
  assert.deepEqual([target.language, ...target.languages], ["de-DE", "de-DE", "en-US"]);

  rememberSystemLanguages({ ...STATUS, language: null, restartRequired: false });
  assert.equal(store.get(KEY), undefined);
  // Linux and macOS report none; nothing is stored or overridden.
  rememberSystemLanguages({ ...STATUS, systemLanguages: [] });
  assert.equal(store.get(KEY), undefined);
});

test("offered languages are tags the shell accepts, named and sorted in the display language", () => {
  for (const tag of SPELLCHECK_LANGUAGES) assert.match(tag, /^[a-z]{2,3}-[A-Z]{2}$/);
  const options = spellCheckLanguageOptions("de", null);
  assert.ok(options.some((option) => option.label.startsWith("Englisch")));
  const labels = options.map((option) => option.label);
  assert.deepEqual(labels, [...labels].sort((a, b) => a.localeCompare(b, "de")));
  assert.ok(spellCheckLanguageOptions("en", "ca-ES").some((o) => o.value === "ca-ES"));
});

test("the row sits under Spell check on desktop and main installs the OS languages first", () => {
  const read = (path: string) =>
    readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  assert.match(
    read("features/settings/tabs/general-tab.tsx"),
    /onCheckedChange=\{setSpellCheck\} \/>\s*<\/SettingsRow>\s*\{isTauri \? <SpellCheckLanguageRow disabled=\{!spellCheck\} \/> : null\}/,
  );
  assert.match(read("main.tsx"), /^(\/\/.*\n|\s*\n)*import "\.\/i18n\/system-languages";/);
});
