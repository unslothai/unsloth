// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  forgetTrustedLinkHosts,
  isTrustedLinkHost,
  loadTrustedLinkHosts,
  rememberLinkHost,
  rememberableLinkHost,
  TRUSTED_LINK_HOSTS_KEY,
} from "../src/features/hub/stores/external-link-trust.ts";
import { readSrc } from "./helpers/kit.ts";

function memoryStorage() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => void map.set(k, v),
    removeItem: (k: string) => void map.delete(k),
  };
}

test("only http(s) links can be remembered, by lowercased host", () => {
  assert.equal(
    rememberableLinkHost("https://HuggingFace.co/unsloth"),
    "huggingface.co",
  );
  assert.equal(rememberableLinkHost("http://example.com./x"), "example.com");
  assert.equal(rememberableLinkHost("mailto:a@example.com"), null);
  assert.equal(rememberableLinkHost("javascript:alert(1)"), null);
  assert.equal(rememberableLinkHost("not a url"), null);
});

test("a remembered host skips the prompt for that exact host only", () => {
  const s = memoryStorage();
  assert.equal(isTrustedLinkHost("https://huggingface.co/a", s), false);
  assert.equal(rememberLinkHost("https://huggingface.co/a", s), true);
  assert.equal(isTrustedLinkHost("https://huggingface.co/b?x=1", s), true);
  assert.equal(isTrustedLinkHost("https://evil.huggingface.co/", s), false);
  assert.equal(isTrustedLinkHost("https://huggingface.co.evil.com/", s), false);
  assert.equal(isTrustedLinkHost("mailto:x@huggingface.co", s), false);
  rememberLinkHost("https://huggingface.co/c", s);
  assert.deepEqual(loadTrustedLinkHosts(s), ["huggingface.co"]);
  forgetTrustedLinkHosts(s);
  assert.equal(isTrustedLinkHost("https://huggingface.co/a", s), false);
});

test("corrupt or missing storage never trusts a link", () => {
  const s = memoryStorage();
  s.setItem(TRUSTED_LINK_HOSTS_KEY, "{not json");
  assert.equal(isTrustedLinkHost("https://huggingface.co/", s), false);
  s.setItem(TRUSTED_LINK_HOSTS_KEY, JSON.stringify({ host: "huggingface.co" }));
  assert.equal(isTrustedLinkHost("https://huggingface.co/", s), false);
  assert.equal(isTrustedLinkHost("https://huggingface.co/", null), false);
  assert.equal(rememberLinkHost("https://huggingface.co/", null), false);
});

test("the confirm dialog offers to remember the host and the store honours it", () => {
  const dialog = readSrc(
    "features/hub/catalog/external-link-confirm-dialog.tsx",
  );
  assert.match(dialog, /Don't ask again for \{rememberHost\}/);
  assert.match(dialog, /if \(remember\) rememberLinkHost\(pendingUrl\)/);
  const store = readSrc("features/hub/stores/external-link-confirm.ts");
  assert.match(
    store,
    /isUnslothSiteUrl\(trimmed\) \|\| isTrustedLinkHost\(trimmed\)/,
  );
});

test("the quant chip ellipsizes long labels and shows the full label on hover", () => {
  const pickers = readSrc(
    "features/model-picker/components/model-selector/pickers.tsx",
  );
  assert.match(
    pickers,
    /title=\{label\}[\s\S]{0,400}<span className="min-w-0 truncate">\{label\}<\/span>/,
  );
  assert.match(pickers, /title=\{quantChip\}[\s\S]{0,300}truncate/);
});
