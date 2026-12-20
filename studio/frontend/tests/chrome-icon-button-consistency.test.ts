import assert from "node:assert/strict";
import test from "node:test";

import { atDefaultUiScale, readSrc } from "./helpers/kit.ts";

const BUTTON_CLASS = /className="([^"]+)"/;
const WHITESPACE = /\s+/;
const RUN_SETTINGS_HEADER =
  /<div className=(?:\{cn\()?"([^"]*h-\[var\(--studio-chat-header-height,48px\)\][^"]*)"/;

function buttonAtMarker(
  contents: string,
  marker: string,
  occurrence = 0,
): string {
  let markerIndex = -1;
  for (let index = 0; index <= occurrence; index += 1) {
    markerIndex = contents.indexOf(marker, markerIndex + 1);
  }
  if (markerIndex === -1) {
    throw new Error(`missing button marker: ${marker}`);
  }
  const start = contents.lastIndexOf("<button", markerIndex);
  const end = contents.indexOf("</button>", markerIndex);
  if (start === -1) {
    throw new Error(`missing button start: ${marker}`);
  }
  if (end === -1) {
    throw new Error(`missing button end: ${marker}`);
  }
  return contents.slice(start, end);
}

function buttonClasses(button: string): Set<string> {
  const classes = BUTTON_CLASS.exec(button)?.[1];
  if (!classes) {
    throw new Error("button has no static className");
  }
  return new Set(classes.split(WHITESPACE));
}

test("run settings shows one toggle at a time: the header's while shut, the panel's corner while open", async () => {
  const [page, panel] = await Promise.all([
    atDefaultUiScale(readSrc("features/chat/chat-page.tsx")),
    atDefaultUiScale(readSrc("features/chat/chat-settings-sheet.tsx")),
  ]);

  assert.ok(page.includes("{settingsOpen && !isCompactLayout && !settingsDockTaken ? null : ("));
  const toggles = [
    buttonAtMarker(page, 'aria-label={t("chatPage.runSettingsButton")}'),
    buttonAtMarker(panel, 'aria-label={t("runSettings.close")}'),
  ];
  for (const toggle of toggles) {
    const classes = buttonClasses(toggle);
    assert.ok(classes.has("size-[30px]"));
    // The top row's hover is a perfect circle for a lone icon.
    assert.ok(classes.has("rounded-full"));
    assert.ok(!classes.has("rounded-[10px]"));
  }
  const header = RUN_SETTINGS_HEADER.exec(panel);
  assert.ok(header);
  const headerClasses = new Set(header[1].split(WHITESPACE));
  assert.ok(
    headerClasses.has("pt-[var(--studio-chat-header-padding-top,11px)]"),
  );
  // The chat header's right inset (scrollbar gutter + 2px), so its corner buttons do not move as it opens.
  assert.ok(headerClasses.has("pr-[calc(var(--thread-scrollbar-gutter,10px)+2px*var(--ui-space-scale,1))]"));
});

test("settings chrome hover shapes: round dialog close, rounded-square cog", async () => {
  const [dialog, sidebar] = await Promise.all([
    atDefaultUiScale(readSrc("features/settings/settings-dialog.tsx")),
    atDefaultUiScale(readSrc("components/app-sidebar.tsx")),
  ]);

  const dialogMain = dialog.slice(dialog.indexOf("<main"));
  const dialogClose = buttonClasses(
    buttonAtMarker(
      dialogMain,
      'aria-label={t("settings.dialog.closeAriaLabel")}',
    ),
  );
  assert.ok(dialogClose.has("size-[30px]"));
  assert.ok(dialogClose.has("rounded-full"));
  assert.ok(!dialogClose.has("rounded-[10px]"));

  const settingsCog = sidebar.slice(sidebar.indexOf("settings cog; sibling"));
  const settingsCogClasses = buttonClasses(
    buttonAtMarker(settingsCog, 'aria-label={t("shell.navigation.settings")}'),
  );
  assert.ok(settingsCogClasses.has("size-[32px]"));
  assert.ok(settingsCogClasses.has("rounded-[10px]"));
  assert.ok(!settingsCogClasses.has("rounded-full"));
});

test("a settings section that fails to load offers Reload with the refresh icon before its label", () => {
  assert.match(
    readSrc("features/settings/settings-dialog.tsx"),
    /<HugeiconsIcon icon=\{Refresh01Icon\} className="size-3\.5" \/>\s*\{this\.props\.reloadLabel\}/,
  );
});
