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

test("only http(s) links on public host names can be remembered, by origin", () => {
  assert.equal(
    rememberableLinkHost("https://HuggingFace.co/unsloth"),
    "https://huggingface.co",
  );
  assert.equal(
    rememberableLinkHost("https://example.com:8443/x"),
    "https://example.com:8443",
  );
  assert.equal(
    rememberableLinkHost("https://huggingface.co@evil.com/"),
    "https://evil.com",
  );
  for (const url of [
    "mailto:a@example.com",
    "javascript:alert(1)",
    "file:///etc/passwd",
    "not a url",
    "http://localhost:8080/",
    "http://127.0.0.1:5000/",
    "http://192.168.1.10/",
    "http://[::1]:3000/",
    "http://printer.local/",
    "http://intranet/",
    "http://example.com./",
  ]) {
    assert.equal(rememberableLinkHost(url), null, url);
  }
});

test("a remembered origin skips the prompt for that exact origin only", () => {
  const s = memoryStorage();
  assert.equal(isTrustedLinkHost("https://huggingface.co/a", s), false);
  assert.equal(rememberLinkHost("https://huggingface.co/a", s), true);
  assert.equal(isTrustedLinkHost("https://huggingface.co/b?x=1", s), true);
  assert.equal(isTrustedLinkHost("http://huggingface.co/b", s), false);
  assert.equal(isTrustedLinkHost("https://huggingface.co:8443/b", s), false);
  assert.equal(isTrustedLinkHost("https://evil.huggingface.co/", s), false);
  assert.equal(isTrustedLinkHost("https://huggingface.co.evil.com/", s), false);
  assert.equal(isTrustedLinkHost("mailto:x@huggingface.co", s), false);
  rememberLinkHost("https://huggingface.co/c", s);
  assert.deepEqual(loadTrustedLinkHosts(s), ["https://huggingface.co"]);
  assert.equal(rememberLinkHost("http://localhost:8080/", s), false);
  forgetTrustedLinkHosts(s);
  assert.equal(isTrustedLinkHost("https://huggingface.co/a", s), false);
});

test("the dialog starts unticked for every prompt", () => {
  const dialog = readSrc(
    "features/hub/catalog/external-link-confirm-dialog.tsx",
  );
  assert.equal(dialog.match(/setRememberFor\(null\);/g)?.length, 2);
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
    /title=\{label\}[\s\S]{0,600}<span className="cap-centered min-w-0 truncate">\{label\}<\/span>/,
  );
  assert.match(pickers, /title=\{quantChip\}[\s\S]{0,600}truncate/);
  const composer = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    composer,
    /function QuantPill[\s\S]{0,140}title=\{quant\}[\s\S]{0,500}\{gguf \? ggufQuantChipLabel\(quant\) : quant\}/,
  );
  assert.match(
    composer,
    /<QuantPill quant=\{soleQuant\} gguf=\{row\.format === "gguf"\} \/>/,
  );
});
