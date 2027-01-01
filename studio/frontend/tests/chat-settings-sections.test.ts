// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Settings > Chat owns composer preferences, followed by conversation and reply settings.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const tab = readSrc("features/settings/tabs/chat-tab.tsx");

function section(titleKey: string): string {
  const start = tab.indexOf(`<SettingsSection title={t("${titleKey}")}>`);
  assert.ok(start !== -1, `${titleKey} section exists`);
  return tab.slice(start, tab.indexOf("</SettingsSection>", start));
}

const labels = (body: string): string[] =>
  [...body.matchAll(/^\s+label=\{t\("([^"]+)"\)\}/gm)].map((match) => match[1]);

const sectionOrder = (keys: string[]): number[] =>
  keys.map((key) => tab.indexOf(`<SettingsSection title={t("${key}")}>`));

const composer = readSrc("features/settings/components/composer-settings.tsx");
const composerBody = (name: string): string => {
  const start = composer.indexOf(`export function ${name}(`);
  assert.ok(start !== -1, `${name} exists`);
  const next = composer.indexOf("\nexport function ", start + 1);
  return composer.slice(start, next === -1 ? undefined : next);
};
const composerLabels = labels;

test("Chat defaults holds the minor composer rows, Share drafts and Plain text composer last", () => {
  const defaults = section("settings.general.chatDefaults");
  assert.deepEqual(labels(defaults), [
    "settings.chat.pastedTextThreshold",
    "settings.appearance.custom.sentAttachments.label",
  ]);
  assert.match(defaults, /<ContextWindowUsageRow \/>/);
  assert.match(
    defaults,
    /<RichTextPasteRow \/>\s*<ShareDraftRow \/>\s*<ComposerFormatRows \/>\s*$/,
    "Share drafts then Plain text composer close the section",
  );
  assert.doesNotMatch(defaults, /isOwner/, "the owner limits sit in Replies");
});

test("Composer keeps behavior and formatting; Appearance holds layout, then the model picker's size and icon style", () => {
  const settings = section("composerSettings.title");
  assert.match(settings, /<ComposerSettings embedded=\{true\} \/>/);
  assert.deepEqual(labels(settings), ["settings.chat.autoScroll"]);
  assert.match(
    settings,
    /<GenerationStatsUpdatesRow \/>\s*$/,
    "scrolling and reply stats sit in Composer",
  );
  assert.ok(
    !tab.includes("settings.chat.groups.customization.title"),
    "layout rows live in Appearance",
  );
  const appearance = readSrc("features/settings/tabs/appearance-tab.tsx");
  const composerStart = appearance.indexOf('<SettingsSection title={t("settings.appearance.composer.title")}>');
  assert.ok(composerStart !== -1 && composerStart < appearance.indexOf('<SettingsSection title={t("settings.appearance.code.title")}>'), "Composer sits just above Code");
  assert.deepEqual(labels(appearance.slice(composerStart, appearance.indexOf("</SettingsSection>", composerStart))), [
    "settings.appearance.custom.chatWidth.label",
    "settings.chat.composerPosition",
  ]);
  assert.match(
    appearance.slice(composerStart),
    /^<SettingsSection[^]*?<\/SettingsSection>\s*<ModelPickerSizeSection \/>\s*<SettingsSection title=\{t\("settings\.appearance\.code\.title"\)\}>/,
  );
  assert.deepEqual(composerLabels(composerBody("ComposerSettings")), [
    "composerSettings.sendShortcut",
    "composerSettings.followUp",
  ]);
  assert.deepEqual(composerLabels(composerBody("ShareDraftRow")), [
    "composerSettings.shareDraft",
  ]);
  assert.deepEqual(composerLabels(composerBody("ComposerFormatRows")), [
    "composerSettings.draftPreview",
  ]);
  assert.deepEqual(composerLabels(composerBody("RichTextPasteRow")), [
    "composerSettings.richPaste",
  ]);
  assert.match(
    composerBody("ContextWindowUsageRow"),
    /<SettingsRow label=\{t\("composerSettings\.showContext"\)\}>/,
  );
  assert.doesNotMatch(settings, /<ComposerFormatRows \/>|<ShareDraftRow \/>/);
  assert.doesNotMatch(settings, /<ContextWindowUsageRow \/>/);
  assert.doesNotMatch(
    section("settings.chat.modelSelection.title"),
    /pickerMonochromeIcons/,
  );
  const display = section("settings.chat.groups.display.title");
  assert.doesNotMatch(
    display,
    /<ContextWindowUsageRow \/>|<ComposerFormatRows \/>/,
  );
  assert.equal(
    tab.match(/<ContextWindowUsageRow \/>|<ComposerFormatRows \/>/g)?.length,
    2,
  );
});

test("Conversations keeps per-chat setup and compaction", () => {
  assert.deepEqual(
    labels(section("settings.chat.groups.conversations.title")),
    [
      "settings.chat.rememberParamsPerModel",
      "settings.chat.currentDate.label",
      "settings.chat.projectAttachments",
      "settings.chat.temporaryByDefault",
      "settings.general.autoTitleNewChats",
      "settings.chat.autoCompact",
      "settings.chat.autoCompactAt",
    ],
  );
});

test("Replies holds background runs and notifications, owner limits last", () => {
  const replies = section("settings.chat.groups.replies.title");
  assert.deepEqual(labels(replies), [
    "settings.chat.keepRunningWhenTabClosed",
    "settings.chat.replyNotification",
  ]);
  assert.match(
    replies,
    /\{isOwner \? <ToolResultLimitRow \/> : null\}\s+\{isOwner \? <FirstTokenTimeoutRow \/> : null\}\s+$/,
  );
});

test("Thinking and tools groups the visibility rows out of Display", () => {
  assert.deepEqual(
    labels(section("settings.chat.groups.thinkingTools.title")),
    [
      "settings.chat.thinking.visibility",
      "settings.chat.tools.visibility",
      "settings.chat.tools.foldIntoThinking",
      "settings.chat.tools.generativeUi",
      "settings.chat.tools.followUpQuestions",
    ],
  );
  const search = section("settings.chat.webSearch.title");
  assert.match(search, /isOwner && <WebSearchRows \/>/);
  assert.deepEqual(labels(search), ["settings.chat.webSearch.images"]);
  assert.deepEqual(labels(section("settings.chat.groups.display.title")), [
    "settings.chat.showLinkPreviews",
    "settings.chat.showResponseModel",
    "settings.chat.showReplyTimes",
    "settings.chat.showGenerationDetails",
    "settings.chat.inlineEditResponse",
    "settings.chat.turnNavigation",
  ]);
});

test("sections run composer, defaults, conversations, replies, thinking and tools, display", () => {
  const [
    composer,
    defaults,
    conversations,
    replies,
    thinkingTools,
    display,
    models,
  ] = sectionOrder([
    "composerSettings.title",
    "settings.general.chatDefaults",
    "settings.chat.groups.conversations.title",
    "settings.chat.groups.replies.title",
    "settings.chat.groups.thinkingTools.title",
    "settings.chat.groups.display.title",
    "settings.chat.modelSelection.title",
  ]);
  assert.ok(
    composer < defaults &&
      defaults < conversations &&
      conversations < replies &&
      replies < thinkingTools &&
      thinkingTools < display &&
      display < models,
  );
  const search = readSrc("features/settings/settings-search.ts");
  for (const key of ["replies", "thinkingTools"]) {
    assert.match(
      search,
      new RegExp(`"settings\\.chat\\.groups\\.${key}\\.title"`),
    );
  }
});

test("page and section resets sit beside their title and only appear once something changed", () => {
  const button = readSrc(
    "features/settings/components/settings-reset-button.tsx",
  );
  assert.match(button, /if \(pristine\) return null;/);
  assert.match(button, /<Button\s+type="button"\s+variant="outline"/);

  const header = (source: string) =>
    source.slice(source.indexOf("<header"), source.indexOf("</header>"));
  const appearanceTab = readSrc("features/settings/tabs/appearance-tab.tsx");
  assert.match(header(appearanceTab), /<ResetCustomizationButton \/>/);
  const appearance = readSrc(
    "features/settings/components/appearance-custom-controls.tsx",
  );
  assert.match(
    appearance.slice(
      appearance.indexOf("export function ResetCustomizationButton"),
    ),
    /<SettingsResetButton\s+pristine=\{pristine\}/,
  );
  const characters = readSrc("features/settings/tabs/characters-tab.tsx");
  assert.match(
    header(characters),
    /<SettingsResetButton\s+pristine=\{pristine\}\s+label=\{t\("settings\.characters\.reset"\)\}/,
  );
  const shortcuts = readSrc(
    "features/settings/tabs/keyboard-shortcuts-tab.tsx",
  );
  assert.match(
    header(shortcuts),
    /<SettingsResetButton\s+pristine=\{pristine\}\s+label=\{t\("settings\.keyboardShortcuts\.resetAll"\)\}/,
  );
  assert.doesNotMatch(shortcuts, /variant="dark"/);

  // The Chat menu reset only resets that section, so it sits beside the section's heading.
  const menu = tab.slice(
    tab.indexOf('title={t("settings.chat.groups.menu.title")}'),
  );
  assert.match(
    menu,
    /^title=\{t\("settings\.chat\.groups\.menu\.title"\)\}\s+description=\{t\("settings\.chat\.menu\.description"\)\}\s+actionAlign="center"\s+action=\{\s*<SettingsResetButton\s+size="sm"\s+pristine=\{plusMenuPristine\}/,
  );
  assert.match(tab, /plusMenuAtDefaults\(state\.pins, state\.order, state\)/);

  // No page keeps the old ruled footer.
  for (const source of [appearanceTab, tab, shortcuts, characters]) {
    assert.doesNotMatch(
      source,
      /flex justify-end border-t border-border\/60 pt-4/,
    );
  }

  for (const [file, key] of [
    ["features/settings/tabs/browser-tab.tsx", "browser.downloadLocationReset"],
    [
      "features/settings/tabs/resources-tab.tsx",
      "settings.resources.storage.resetAction",
    ],
  ] as const) {
    const source = readSrc(file);
    const button = source.slice(
      source.lastIndexOf("<Button", source.indexOf(`t("${key}")`)),
      source.indexOf(`t("${key}")`),
    );
    assert.match(button, /variant="outline"/, `${key} is an outline button`);
  }
});

test("the draft preview switch reads as the preview it turns on, over the stored plain-text preference", () => {
  const rows = composerBody("ComposerFormatRows");
  assert.match(rows, /checked=\{!prefs\.plainTextComposer\}/);
  assert.match(
    rows,
    /onCheckedChange=\{\(on\) => prefs\.setPlainTextComposer\(!on\)\}/,
  );
});

test("managed accounts can restore the GPU memory tip without access to System", () => {
  assert.match(
    section("settings.chat.modelSelection.title"),
    /\{!isOwner \? <IgpuCarveoutTipRow \/> : null\}/,
  );
  assert.match(readSrc("features/settings/tabs/resources-tab.tsx"), /<IgpuCarveoutTipRow \/>/);
});
