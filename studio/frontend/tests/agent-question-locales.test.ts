// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { LOCALES, loadLocaleMessages, messages, translate } = await import(
  "../src/i18n/messages.ts"
);
type Locale = keyof typeof LOCALES;

for (const locale of Object.keys(LOCALES) as Locale[]) {
  test(`${locale}: resume and question messages load and interpolate without English fallback`, async () => {
    await loadLocaleMessages(locale);
    const local = messages[locale]?.chatAgent;
    assert.ok(local && typeof local === "object");
    assert.deepEqual(
      Object.keys(local).sort(),
      Object.keys(messages.en.chatAgent).sort(),
    );
    const progress = translate(
      "chatAgent.progress",
      { current: 2, total: 5 },
      locale,
    );
    assert.ok(progress.includes("2") && progress.includes("5"));
    assert.doesNotMatch(progress, /\{(?:current|total)\}/);
    assert.equal(translate("chatAgent.send", undefined, locale), local.send);
    assert.equal(
      translate("chatAgent.sendAll", undefined, locale),
      local.sendAll,
    );
    assert.equal(
      translate("chatAgent.customLabel", undefined, locale),
      local.customLabel,
    );
    if (locale !== "en")
      assert.notEqual(
        local.chooseChatModel,
        messages.en.chatAgent.chooseChatModel,
      );
  });
}
