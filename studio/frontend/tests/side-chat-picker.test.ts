// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import * as jsx from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import * as context from "../src/components/assistant-ui/composer-model-picker/context.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("Side chat shares the model controls but not the primary picker or Run request", () => {
  const { SideChatComposerModelPickerProvider: Side } = loadWithStubs<{
    SideChatComposerModelPickerProvider: React.ComponentType<React.PropsWithChildren<{ active: boolean; onOpen: () => void }>>;
  }>(new URL("../src/features/chat/components/side-chat-composer-model-picker.tsx", import.meta.url), {
    react: React,
    "react/jsx-runtime": jsx,
    "@/components/assistant-ui/composer-model-picker/context": context,
  });
  let refreshes = 0;
  const main = {
    open: true, onOpenChange: assert.fail, configRequest: { requestId: "main" },
    models: [], onPick() {}, eject() {},
  } as unknown as context.ComposerModelPickerSource;
  function Chip() {
    const side = context.useComposerModelPickerSource();
    assert.ok(side);
    assert.equal(side.open, false);
    assert.equal(side.configRequest, null);
    assert.equal(side.models, main.models);
    assert.equal(side.onPick, main.onPick);
    assert.equal(side.eject, main.eject);
    side.onOpenChange(true);
    return null;
  }
  for (const active of [false, true]) {
    renderToStaticMarkup(React.createElement(context.ComposerModelPickerContext.Provider, { value: main },
      React.createElement(Side, { active, onOpen: () => refreshes++ }, React.createElement(Chip))));
    assert.equal(refreshes, Number(active));
  }
  assert.match(readSrc("features/chat/components/side-chat.tsx"), /<SideChatComposerModelPickerProvider[^>]*>\s*<SideChatView/);
});
