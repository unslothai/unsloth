// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  ComposerModelPickerContext,
  type ComposerModelPickerSource,
  useComposerModelPickerSource,
  useSideChatModelPickerSource,
} from "../src/components/assistant-ui/composer-model-picker/context.ts";
import { readSrc } from "./helpers/kit.ts";

test("Side Chat ignores primary picker and Run requests and refreshes only on active open", () => {
  const noop = () => {};
  const source: ComposerModelPickerSource = {
    models: [{ id: "local/model", name: "Model" }],
    loraModels: [], externalModels: [], externalConnections: [],
    onPick: noop, eject: noop, ejectAll: noop,
    open: true, onOpenChange: noop,
    configRequest: { requestId: "primary", id: "local/model", meta: { source: "local", isLora: false } },
    onConfigRequestAdopted: noop, onFoldersChange: noop, onModelsChange: noop,
    deleteDisabled: false, activeModelConfig: null, loadedContextLength: null, loaded: false,
  };
  function Primary() {
    const picker = useComposerModelPickerSource();
    assert.equal(picker, source);
    return null;
  }
  let refreshes: number;
  let changeOpen: ComposerModelPickerSource["onOpenChange"];
  function Side({ active }: { active: boolean }) {
    const picker = useSideChatModelPickerSource(active, () => refreshes++);
    assert.ok(picker);
    changeOpen = picker.onOpenChange;
    assert.equal(picker.open, false);
    assert.equal(picker.configRequest, null);
    assert.equal(picker.models, source.models);
    assert.equal(picker.onPick, source.onPick);
    assert.equal(picker.eject, source.eject);
    return null;
  }
  for (const active of [false, true]) {
    refreshes = 0;
    changeOpen = () => assert.fail("Side Chat did not render");
    renderToStaticMarkup(createElement(ComposerModelPickerContext.Provider, { value: source },
      createElement(Primary), createElement(Side, { active })));
    changeOpen(false);
    assert.equal(refreshes, 0);
    changeOpen(true);
    assert.equal(refreshes, Number(active));
  }
});

test("Side Chat's Thread uses its own picker scope", () => {
  const view = readSrc("features/chat/components/side-chat.tsx");
  assert.match(view, /const pickerSource = useSideChatModelPickerSource\(active, onPickerOpen\);/);
  assert.match(view, /<ComposerModelPickerContext.Provider value=\{pickerSource\}>\s*<Thread hideWelcome=\{true\} \/>\s*<\/ComposerModelPickerContext.Provider>/);
});

test("Side Chat's model chip does not count as the primary composer's", () => {
  const source = readSrc("features/chat/chat-page.tsx").match(/^function composerModelChipShown\(\)[^]*?^\}/m)?.[0];
  assert.ok(source);
  const chip = (shown: boolean, inside: string) => ({
    getClientRects: () => (shown ? [{}] : []),
    closest: (selector: string) => (inside && selector.split(", ").includes(inside) ? {} : null),
  });
  const shownWith = (...chips: ReturnType<typeof chip>[]) =>
    new Function("document", `${stripTypeScriptTypes(source)}; return composerModelChipShown();`)({ querySelectorAll: () => chips });
  assert.equal(shownWith(chip(true, ""), chip(true, "[data-side-chat]")), true);
  assert.equal(shownWith(chip(false, ""), chip(true, "[data-side-chat]")), false);
});
