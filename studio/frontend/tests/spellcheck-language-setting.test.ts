// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";

import {
  SPELLCHECK_LANGUAGES,
  type SpellCheckLanguageStatus,
  autoLocaleLanguages,
  spellCheckLanguageLabel,
  spellCheckLanguageOptions,
} from "../src/features/settings/api/spellcheck-language.ts";
import { en } from "../src/i18n/locales/en.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const API = new URL(
  "../src/features/settings/api/spellcheck-language.ts",
  import.meta.url,
);
const GENERAL_TAB = new URL(
  "../src/features/settings/tabs/general-tab.tsx",
  import.meta.url,
);
const ROW = new URL(
  "../src/features/settings/components/spellcheck-language-row.tsx",
  import.meta.url,
);
const SEARCH = new URL(
  "../src/features/settings/settings-search.ts",
  import.meta.url,
);

const STATUS: SpellCheckLanguageStatus = {
  language: "en-US",
  configurable: true,
  restartRequired: true,
};

type ApiModule = {
  loadSpellCheckLanguage: () => Promise<SpellCheckLanguageStatus>;
  updateSpellCheckLanguage: (
    language: string | null,
  ) => Promise<SpellCheckLanguageStatus>;
};

test("the api calls the desktop commands by name", async () => {
  const calls: [string, unknown][] = [];
  const api = loadWithStubs<ApiModule>(API, {
    "@tauri-apps/api/core": {
      invoke: async (command: string, args?: unknown) => {
        calls.push([command, args]);
        return STATUS;
      },
    },
  });
  assert.deepEqual(await api.loadSpellCheckLanguage(), STATUS);
  await api.updateSpellCheckLanguage("en-US");
  await api.updateSpellCheckLanguage(null);
  assert.deepEqual(calls, [
    ["get_spellcheck_language", undefined],
    ["set_spellcheck_language", { language: "en-US" }],
    ["set_spellcheck_language", { language: null }],
  ]);
});

test("every offered language is a tag the desktop shell accepts", () => {
  // Mirrors spellcheck_language::normalize: lower-case language, upper-case region.
  for (const tag of SPELLCHECK_LANGUAGES) {
    assert.match(tag, /^[a-z]{2,3}-[A-Z]{2}$/, tag);
  }
  assert.equal(new Set(SPELLCHECK_LANGUAGES).size, SPELLCHECK_LANGUAGES.length);
  assert.ok(SPELLCHECK_LANGUAGES.includes("en-US"));
});

test("languages are named in the display language and sorted by name", () => {
  assert.match(spellCheckLanguageLabel("en-US", "en"), /English/);
  assert.match(spellCheckLanguageLabel("de-DE", "de"), /^Deutsch/);
  assert.match(spellCheckLanguageLabel("en-US", "de"), /Englisch/);
  assert.equal(spellCheckLanguageLabel("not a tag", "en"), "not a tag");

  const options = spellCheckLanguageOptions("en", null);
  assert.equal(options.length, SPELLCHECK_LANGUAGES.length);
  const labels = options.map((option) => option.label);
  assert.deepEqual(
    labels,
    [...labels].sort((a, b) => a.localeCompare(b, "en")),
  );
});

test("a stored language outside the list stays pickable", () => {
  const options = spellCheckLanguageOptions("en", "ca-ES");
  assert.equal(options.length, SPELLCHECK_LANGUAGES.length + 1);
  assert.ok(options.some((option) => option.value === "ca-ES"));
  assert.equal(
    spellCheckLanguageOptions("en", "en-US").length,
    SPELLCHECK_LANGUAGES.length,
  );
});

test("the row sits under Spell check, on desktop only, and is searchable", () => {
  const tab = readFileSync(GENERAL_TAB, "utf8");
  const spellCheck = tab.indexOf(
    "<Switch checked={spellCheck} onCheckedChange={setSpellCheck} />",
  );
  const row = tab.indexOf(
    "{isTauri ? <SpellCheckLanguageRow disabled={!spellCheck} /> : null}",
  );
  assert.ok(spellCheck > 0 && row > spellCheck);

  const source = readFileSync(ROW, "utf8");
  assert.match(source, /if \(!status\?\.configurable\) return null;/);
  assert.match(source, /relaunchToApplyGpuRendering\(\)/);
  assert.match(
    source,
    /updateSpellCheckLanguage\(\s*value === SYSTEM \? null : value,?\s*\)/,
  );
  assert.equal(
    source.match(/setSystemLanguages\(autoLocaleLanguages\((loaded|saved)\)\)/g)
      ?.length,
    2,
  );

  assert.ok(
    readFileSync(SEARCH, "utf8").includes(
      '"settings.appearance.language.spellCheckLanguage"',
    ),
  );
});

test("Auto reads the system's languages only while a picked one replaces them", () => {
  const windows = { ...STATUS, systemLanguages: ["de-DE", "en-US"] };
  assert.deepEqual(autoLocaleLanguages(windows), ["de-DE", "en-US"]);
  // Going back to the system language keeps them until the restart applies it.
  assert.deepEqual(autoLocaleLanguages({ ...windows, language: null }), [
    "de-DE",
    "en-US",
  ]);
  assert.equal(
    autoLocaleLanguages({
      ...windows,
      language: null,
      restartRequired: false,
    }),
    null,
  );
  assert.equal(autoLocaleLanguages({ ...STATUS, systemLanguages: [] }), null);
  assert.equal(autoLocaleLanguages(STATUS), null);
});

test("only the system-language helper reads the navigator's languages", () => {
  // A Windows spell check language replaces them, so Auto settings read systemLanguages().
  const src = new URL("../src/", import.meta.url);
  const readers = (readdirSync(src, { recursive: true }) as string[])
    .filter((file) => /\.tsx?$/.test(file))
    .filter((file) =>
      /navigator(Ref)?\??\.languages?\b/.test(
        readFileSync(new URL(file, src), "utf8"),
      ),
    )
    .map((file) => file.replaceAll("\\", "/"))
    .sort();
  assert.deepEqual(readers, [
    "features/chat/mcp-apps/mcp-app-frame.tsx",
    "i18n/system-languages.ts",
  ]);
});

test("the copy exists", () => {
  const copy = en.settings.appearance.language;
  assert.equal(copy.spellCheckLanguage, "Spell check language");
  assert.ok(copy.spellCheckLanguageDescription.length > 0);
  assert.equal(copy.spellCheckLanguageSystem, "System language");
  assert.ok(copy.spellCheckLanguageSaveError.length > 0);
});
