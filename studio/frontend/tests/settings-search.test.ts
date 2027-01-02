// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  SETTINGS_SEARCH_INDEX,
  SETTINGS_SEARCH_KEYWORDS,
  createSettingsSearchIndex,
  renderedSearchEntries,
  searchRowMatches,
  searchTabMatches,
  settingsSearchRows,
} from "../src/features/settings/settings-search.ts";
import { OWNER_ONLY_SETTINGS_TABS } from "../src/features/settings/settings-tab-visibility.ts";
import { en } from "../src/i18n/locales/en.ts";
import { foldSearchText as normalizeSearchText, searchTerms as searchTokens } from "../src/lib/search-match.ts";

const UPDATE_ENTRY = "settings.about.updates";
const INTERFACE_SCALE_ENTRY = "settings.appearance.custom.interfaceScale.label";

test("composer behavior searches route to Chat, composer layout to Appearance", () => {
  const keys = [
    "composerSettings.title",
    "composerSettings.sendShortcut",
    "composerSettings.followUp",
    "composerSettings.shareDraft",
    "composerSettings.draftPreview",
    "composerSettings.richPaste",
    "settings.chat.pastedTextThreshold",
    "composerSettings.showContext",
    "settings.appearance.custom.sentAttachments.label",
  ];
  const appearanceKeys = [
    "settings.appearance.composer.title",
    "settings.appearance.custom.chatWidth.label",
    "settings.chat.composerPosition",
    "chatBackground.outline",
    "settings.chat.modelPickerSize.title",
    "settings.chat.modelSelection.pickerMonochromeIcons",
  ];
  for (const desktop of [false, true]) {
    const index = createSettingsSearchIndex({ desktop, closeToTray: desktop, menuBarIcon: false });
    for (const key of keys) {
      const tabs = Object.entries(index).flatMap(([tab, entries]) =>
        entries.filter((entry) => entry === key).map(() => tab),
      );
      assert.deepEqual(tabs, ["chat"], `${key} has exactly one destination`);
    }
    for (const key of appearanceKeys) {
      const tabs = Object.entries(index).flatMap(([tab, entries]) =>
        entries.filter((entry) => entry === key).map(() => tab),
      );
      assert.deepEqual(tabs, ["appearance"], `${key} has exactly one destination`);
    }
  }
});

test("desktop update searches route to General", () => {
  const index = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });

  assert.ok(index.general.includes(UPDATE_ENTRY));
  assert.ok(!index.about.includes(UPDATE_ENTRY));
});

test("browser update searches keep routing to About", () => {
  const index = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.ok(!index.general.includes(UPDATE_ENTRY));
  assert.ok(index.about.includes(UPDATE_ENTRY));
});

test("interface scale is searchable on every build", () => {
  const desktop = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.ok(desktop.appearance.includes(INTERFACE_SCALE_ENTRY));
  assert.ok(browser.appearance.includes(INTERFACE_SCALE_ENTRY));
  assert.equal(
    desktop.appearance.filter((key) => key === INTERFACE_SCALE_ENTRY).length,
    1,
  );
});

// The feature's search terms are not substrings of its labels.
test("model memory rows are reachable by the terms the feature is about", () => {
  const index = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });
  const rows = [
    "settings.resources.modelMemory.title",
    "settings.resources.modelMemory.keepResident",
    "settings.resources.modelMemory.noRamReserve",
  ] as const;

  for (const row of rows) {
    assert.ok(index.resources.includes(row), `${row} is indexed under Resources`);
    assert.equal(
      SETTINGS_SEARCH_KEYWORDS[row],
      "settings.resources.modelMemory.modelMemoryKeywords",
      `${row} has synonyms`,
    );
  }

  for (const term of ["mlock", "vram", "ulimit", "memlock", "pin"]) {
    assert.ok(
      en.settings.resources.modelMemory.modelMemoryKeywords.includes(term),
      `search matches "${term}"`,
    );
  }
});

const DESKTOP_STARTUP_ENTRIES = [
  "settings.general.startup.sectionTitle",
  "settings.general.startup.launchAtLogin",
  "settings.general.desktopApp.serverPort",
] as const;
const CLOSE_TO_TRAY_ENTRY = "settings.general.startup.closeToTray";
const CURRENT_DATE_ENTRY = "settings.chat.currentDate.label";

test("the current date prompt setting is searchable under Chat", () => {
  const index = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.ok(index.chat.includes(CURRENT_DATE_ENTRY));
});

test("desktop startup entries are absent from browser search", () => {
  const desktop = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  for (const entry of DESKTOP_STARTUP_ENTRIES) {
    assert.ok(desktop.general.includes(entry));
    assert.ok(!browser.general.includes(entry));
  }
});

test("the repair row is searchable on the desktop, where it exists", () => {
  // The PyTorch GPU error sends users to Settings search; browsers don't render this row.
  const desktop = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.ok(desktop.general.includes("settings.general.repairInstall.label"));
  assert.ok(!browser.general.includes("settings.general.repairInstall.label"));
});

test("close to tray is searchable only on supported desktops", () => {
  const supported = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const mac = createSettingsSearchIndex({ desktop: true, closeToTray: false, menuBarIcon: false });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.ok(supported.general.includes(CLOSE_TO_TRAY_ENTRY));
  assert.ok(!mac.general.includes(CLOSE_TO_TRAY_ENTRY));
  assert.ok(!browser.general.includes(CLOSE_TO_TRAY_ENTRY));
});

const KEEP_AWAKE_ENTRY = "settings.general.power.keepAwake";

test("keep computer awake is searchable on every desktop and never in a browser", () => {
  const windows = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const mac = createSettingsSearchIndex({ desktop: true, closeToTray: false, menuBarIcon: true });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.ok(windows.general.includes(KEEP_AWAKE_ENTRY));
  assert.ok(mac.general.includes(KEEP_AWAKE_ENTRY));
  assert.ok(!browser.general.includes(KEEP_AWAKE_ENTRY));
});

const MENU_BAR_ICON_ENTRY = "settings.general.startup.menuBarIcon";

test("menu bar icon is searchable only when the platform supports it", () => {
  const mac = createSettingsSearchIndex({ desktop: true, closeToTray: false, menuBarIcon: true });
  const windows = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  for (const entry of [MENU_BAR_ICON_ENTRY, "settings.general.startup.hideFromDock"] as const) {
    assert.ok(mac.general.includes(entry));
    assert.ok(!windows.general.includes(entry));
    assert.ok(!browser.general.includes(entry));
  }
});

test("the endpoint rows are searchable only while Hugging Face serves, as they render", () => {
  const index = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });
  const endpoint = ["settings.general.hub.endpoint", "settings.general.hub.datasetsServer"] as const;
  const modelScope = renderedSearchEntries(index, "general", "modelscope");
  const huggingFace = renderedSearchEntries(index, "general", "huggingface");
  assert.deepEqual(endpoint.map((key) => [huggingFace.includes(key), modelScope.includes(key)]), [[true, false], [true, false]]);
  assert.ok(modelScope.includes("settings.general.hub.source"));
});

const MCP_ENTRY = "settings.apiKeys.mcp.title";

test("agent access (MCP) is found at the end of Agents, and on API for the owner, by the protocol and the agents' names", () => {
  const index = createSettingsSearchIndex({
    desktop: false,
    closeToTray: false,
    menuBarIcon: false,
  });
  assert.equal(index.agents.at(-1), MCP_ENTRY);
  assert.ok(OWNER_ONLY_SETTINGS_TABS.has("agents"));
  assert.ok(
    renderedSearchEntries(index, "api-keys", "huggingface", true).includes(
      MCP_ENTRY,
    ),
  );
  assert.ok(
    !renderedSearchEntries(index, "api-keys", "huggingface", false).includes(
      MCP_ENTRY,
    ),
  );
  const keywordsKey = SETTINGS_SEARCH_KEYWORDS[MCP_ENTRY];
  assert.equal(keywordsKey, "settings.apiKeys.mcp.keywords");
  const haystack =
    `${en.settings.apiKeys.mcp.title} ${en.settings.apiKeys.mcp.keywords}`.toLowerCase();
  for (const term of ["mcp", "claude", "codex", "model context protocol"]) {
    assert.ok(haystack.includes(term), `search matches "${term}"`);
  }
});

const TOOL_RESULT_LIMIT_ENTRY = "settings.chat.toolResultLimit";

test("the tool output length is found by truncate and limit, by the owner only", () => {
  const index = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });
  assert.ok(index.chat.includes(TOOL_RESULT_LIMIT_ENTRY));
  const haystack =
    `${en.settings.chat.toolResultLimit} ${en.settings.chat.toolResultLimitKeywords}`.toLowerCase();
  for (const term of ["truncat", "limit", "tool output", "characters", "mcp"]) {
    assert.ok(haystack.includes(term), `search matches "${term}"`);
  }
  assert.ok(renderedSearchEntries(index, "chat", "huggingface", true).includes(TOOL_RESULT_LIMIT_ENTRY));
  assert.ok(!renderedSearchEntries(index, "chat", "huggingface", false).includes(TOOL_RESULT_LIMIT_ENTRY));
});

test("the multi-model, idle unload and keepKv rows are found where they render", () => {
  const index = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });
  const rows = [
    ["resources", "settings.resources.modelMemory.multiModel", "settings.resources.modelMemory.multiModelKeywords", "evict"],
    ["resources", "settings.general.modelAutoSwitch.idleUnload", "settings.resources.modelMemory.modelMemoryKeywords", "idle"],
    ["resources", "settings.general.modelAutoSwitch.mediaIdleUnload", "settings.resources.modelMemory.mediaIdleUnloadKeywords", "ttl"],
    ["api-keys", "settings.general.modelAutoSwitch.keepKv", "settings.general.modelAutoSwitch.keepKvKeywords", "kv"],
  ] as const;
  for (const [tab, row, keywordsKey, term] of rows) {
    assert.ok(index[tab].includes(row), `${row} is indexed under ${tab}`);
    assert.equal(SETTINGS_SEARCH_KEYWORDS[row], keywordsKey);
    const keywords = keywordsKey.split(".").reduce<unknown>((node, part) => (node as Record<string, unknown>)[part], en);
    assert.ok(String(keywords).includes(term), `${row} matches "${term}"`);
  }
  assert.ok(!index["api-keys"].includes("settings.general.modelAutoSwitch.mediaIdleUnload"));
  // ModelAutoSwitchSection is owner-only on a tab every account sees.
  assert.ok(!renderedSearchEntries(index, "api-keys", "huggingface", false).includes("settings.general.modelAutoSwitch.keepKv"));
});

const GPU_RENDERING_ENTRY = "settings.appearance.gpuRendering.label";

test("GPU rendering is searchable on desktop only", () => {
  // The Rendering section is desktop only, so the browser build has no row to scroll to.
  const desktop = createSettingsSearchIndex({ desktop: true, closeToTray: false, menuBarIcon: true });
  const browser = createSettingsSearchIndex({ desktop: false, closeToTray: false, menuBarIcon: false });

  assert.equal(desktop.appearance.filter((key) => key === GPU_RENDERING_ENTRY).length, 1);
  assert.ok(!browser.appearance.includes(GPU_RENDERING_ENTRY));
  // Indexed in render order: after Preferences, before the sidebar nav section.
  assert.equal(
    desktop.appearance.indexOf(GPU_RENDERING_ENTRY) + 1,
    desktop.appearance.indexOf("settings.appearance.sidebarNav.title"),
  );
  assert.equal(desktop.appearance.length, browser.appearance.length + 1);
});


test("ML startup warmup is searchable in General for the owner on web and desktop", () => {
  const entries = [
    "settings.general.mlWarmup.sectionTitle",
    "settings.general.mlWarmup.hardwareLabel",
    "settings.general.mlWarmup.textLabel",
    "settings.general.mlWarmup.datasetsLabel",
    "settings.general.mlWarmup.mediaLabel",
    "settings.general.mlWarmup.quantizationLabel",
  ] as const;
  for (const desktop of [false, true]) {
    const index = createSettingsSearchIndex({
      desktop,
      closeToTray: false,
      menuBarIcon: false,
    });
    for (const entry of entries) {
      assert.ok(renderedSearchEntries(index, "general", "huggingface", true).includes(entry));
      assert.ok(!renderedSearchEntries(index, "general", "huggingface", false).includes(entry));
    }
  }
});

const translate = (key: string): string =>
  key
    .split(".")
    .reduce<unknown>(
      (node, part) => (node as Record<string, unknown>)?.[part],
      en,
    ) as string;

function searchTab(tab: "personalization" | "resources", query: string): string[] {
  const index = createSettingsSearchIndex({
    desktop: false,
    closeToTray: false,
    menuBarIcon: false,
  });
  const rows = settingsSearchRows(
    renderedSearchEntries(index, tab, "huggingface"),
    tab,
    translate,
  );
  const tabHaystack = normalizeSearchText(
    tab === "personalization" ? "Personalization" : "System",
  );
  const tokens = searchTokens(query);
  return rows
    .filter((row) => searchRowMatches(row, tabHaystack, tokens))
    .map((row) => row.label);
}

test("searching for reply chime finds the sound switch", () => {
  const rows = settingsSearchRows(SETTINGS_SEARCH_INDEX.chat, "chat", translate);
  const matches = rows.filter((row) =>
    searchRowMatches(row, "chat", searchTokens("reply chime")),
  );
  assert.deepEqual(matches.map((row) => row.label), [en.settings.chat.replyChime]);
  assert.ok(matches[0] && searchRowMatches(matches[0], "chat", searchTokens("response sound")));
});

test("searching memory finds the learned memory rows, in render order", () => {
  const hits = searchTab("personalization", "Memory");
  for (const label of [
    "Memory",
    "Use memory",
    "Memories for",
    "Custom instructions",
  ]) {
    assert.ok(hits.includes(label), `"Memory" finds ${label}`);
  }
  assert.ok(hits.indexOf("Memory") < hits.indexOf("Custom instructions"));
  assert.ok(searchTab("personalization", "remember facts").includes("Use memory"));
  assert.ok(searchTab("personalization", "memories").includes("Use memory"));
});

test("every learned memory label is a rendered scroll target", async () => {
  const { readFile } = await import("node:fs/promises");
  const source = await readFile(
    new URL(
      "../src/features/settings/components/learned-memory-section.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  for (const label of ["Memory", "Use memory", "Memories for"]) {
    assert.match(source, new RegExp(`(title|label)="${label}"`));
  }
});

test("words match in any order and may name the tab", () => {
  assert.ok(
    searchTab("resources", "memory gpu").includes(
      en.settings.resources.modelMemory.keepResident,
    ),
  );
  assert.ok(searchTab("personalization", "personalization memory").includes("Use memory"));
  assert.equal(searchTab("personalization", "personalization").length < 15, true);
  assert.deepEqual(searchTab("personalization", "memory zzzz"), []);
});

test("search ignores case and accents", () => {
  assert.equal(normalizeSearchText("Mémoire ÉLÈVE"), "memoire eleve");
  assert.deepEqual(searchTokens("  Use   MEMORY "), ["use", "memory"]);
  assert.ok(
    searchTabMatches(normalizeSearchText("API keys"), searchTokens("keys api")),
  );
  assert.equal(searchTabMatches(normalizeSearchText("API keys"), []), false);
});

test("llama.cpp searches find the engine rows and the custom folder on System", () => {
  const index = createSettingsSearchIndex({ desktop: true, closeToTray: true, menuBarIcon: false });
  const rows = settingsSearchRows(index.resources, "resources", translate);
  const tabHaystack = normalizeSearchText("System");
  const hits = (query: string) =>
    rows.filter((row) => searchRowMatches(row, tabHaystack, searchTokens(query))).map((row) => row.label);
  for (const query of ["llama", "llama.cpp", "custom llama", "llama-server"]) {
    assert.ok(hits(query).includes("Custom llama.cpp folder"), `${query}: ${hits(query).join(", ")}`);
  }
  assert.ok(hits("gguf engine").includes("GGUF inference engine"));
});

test("MCP and provider searches lead to the Connectors header", () => {
  const [row] = settingsSearchRows(SETTINGS_SEARCH_INDEX.connectors, "connectors", (key) => key);
  assert.equal(row.label, "settings.tabs.connectors");
  for (const term of ["mcp", "oauth", "github", "gmail", "google workspace", "notion"]) {
    assert.ok(row.haystack.includes(term), term);
  }
});
