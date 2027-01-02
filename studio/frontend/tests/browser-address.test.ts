// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { fileNameFromUrl, isLoopbackUrl, isPrivateLanUrl, resolveAddress, unwrapRedirect, withBaseUrl } from "../src/features/browser/address.ts";

test("the address bar takes URLs as typed and hosts as https", () => {
  assert.equal(resolveAddress("https://unsloth.ai/docs", "duckduckgo"), "https://unsloth.ai/docs");
  assert.equal(resolveAddress("  docs.unsloth.ai/get-started ", "duckduckgo"), "https://docs.unsloth.ai/get-started");
  for (const lan of ["192.168.1.10:8080", "10.0.0.5/admin", "[fd00::1]:8080"]) assert.equal(resolveAddress(lan, "duckduckgo"), `http://${lan}`);
  assert.equal(resolveAddress("1.1.1.1", "duckduckgo"), "https://1.1.1.1");
  // URL parsing would read this as 10.0.0.5.
  assert.match(resolveAddress("10.5", "duckduckgo") ?? "", /duckduckgo\.com/);
  assert.equal(resolveAddress("localhost:8888", "duckduckgo"), "http://localhost:8888");
  assert.equal(resolveAddress("127.0.0.1:7860/app", "duckduckgo"), "http://127.0.0.1:7860/app");
  assert.equal(resolveAddress("[::1]:3000", "duckduckgo"), "http://[::1]:3000");
  assert.equal(resolveAddress("[2606:4700:4700::1111]", "duckduckgo"), "https://[2606:4700:4700::1111]");
  assert.equal(resolveAddress("example.xn--p1ai/a", "duckduckgo"), "https://example.xn--p1ai/a");
  assert.equal(resolveAddress("пример.рф", "duckduckgo"), "https://пример.рф");
  assert.equal(resolveAddress("   ", "duckduckgo"), null);
});

test("anything else is a search on the chosen engine", () => {
  assert.equal(
    resolveAddress("unsloth fine-tuning", "duckduckgo"),
    "https://html.duckduckgo.com/html/?q=unsloth%20fine-tuning",
  );
  assert.equal(resolveAddress("what is lora", "google"), "https://www.google.com/search?q=what%20is%20lora");
  assert.match(resolveAddress("node.js tutorial", "bing") ?? "", /^https:\/\/www\.bing\.com\/search\?q=/);
});

test("a dotted file or project name is a search, not a host", () => {
  for (const name of ["llama.cpp", "node.js", "package.json", "index.html", "model.safetensors", "Qwen3-8B.Q4_K_M.gguf"]) {
    assert.equal(resolveAddress(name, "duckduckgo"), `https://html.duckduckgo.com/html/?q=${encodeURIComponent(name)}`);
  }
  assert.equal(resolveAddress("unsloth.ai", "duckduckgo"), "https://unsloth.ai");
  assert.equal(resolveAddress("docs.rs/serde", "duckduckgo"), "https://docs.rs/serde");
  assert.equal(resolveAddress("docs.python.org/3", "duckduckgo"), "https://docs.python.org/3");
  assert.equal(resolveAddress("github.com/ggml-org/llama.cpp", "duckduckgo"), "https://github.com/ggml-org/llama.cpp");
  assert.equal(resolveAddress("build.ts:8443", "duckduckgo"), "https://build.ts:8443");
  assert.equal(resolveAddress("build.ts/admin", "duckduckgo"), "https://build.ts/admin");
});

test("search engines' click-tracking hops are skipped, only to another web page", () => {
  assert.equal(
    unwrapRedirect("https://duckduckgo.com/l/?uddg=https%3A%2F%2Funsloth.ai%2Fdocs&rut=abc"),
    "https://unsloth.ai/docs",
  );
  assert.equal(unwrapRedirect("https://www.google.com/url?q=https://unsloth.ai/&sa=U"), "https://unsloth.ai/");
  assert.equal(unwrapRedirect("https://www.google.co.uk/url?q=https://unsloth.ai/"), "https://unsloth.ai/");
  assert.equal(unwrapRedirect("https://google.com.au/url?q=https://unsloth.ai/"), "https://unsloth.ai/");
  for (const hop of [
    "https://unsloth.ai/l/?uddg=x",
    "https://evilduckduckgo.com/l/?uddg=https%3A%2F%2Funsloth.ai%2F",
    "https://google.com.evil.example/url?q=https://phish.example/",
    ...["javascript:alert(1)", "file:///etc/passwd"].map(
      (target) => `https://duckduckgo.com/l/?uddg=${encodeURIComponent(target)}`,
    ),
  ]) {
    assert.equal(unwrapRedirect(hop), hop);
  }
});

test("a document without a title is named by its path", () => {
  assert.equal(fileNameFromUrl("https://arxiv.org/pdf/1706.03762"), "1706.03762");
  assert.equal(fileNameFromUrl("https://example.com/files/My%20Report.pdf"), "My Report.pdf");
  assert.equal(fileNameFromUrl("https://example.com/"), "example.com");
  assert.equal(fileNameFromUrl("https://cdn.example.com/files/report%zz.pdf"), "report%zz.pdf");
});

test("a saved page gets its base URL back", () => {
  assert.equal(
    withBaseUrl("<!doctype html><html><head><title>x</title>", "https://a.example/d/?q=1&r=\"2\""),
    '<!doctype html><html><head><base href="https://a.example/d/?q=1&amp;r=&quot;2&quot;"><title>x</title>',
  );
  assert.equal(withBaseUrl("<!DOCTYPE html><p>x", "https://a.example/"), '<!DOCTYPE html><base href="https://a.example/"><p>x');
  assert.equal(withBaseUrl("<p>x", "https://a.example/"), '<base href="https://a.example/"><p>x');
  const start = performance.now();
  withBaseUrl("<head<!doctype".repeat(10_000), "https://a.example/");
  assert.ok(performance.now() - start < 1000);
});

test("bare host matching stays linear on long input", () => {
  const start = performance.now();
  resolveAddress(`${"a.".repeat(50_000)}!`, "duckduckgo");
  resolveAddress(`${"a".repeat(100_000)}.`, "duckduckgo");
  assert.ok(performance.now() - start < 1000);
});

test("only this machine written as itself counts as a local address", () => {
  for (const url of ["http://localhost:7860/", "https://LOCALHOST/", "http://127.0.0.1:3000", "http://127.1:3000/", "http://[::1]:5173/"]) {
    assert.equal(isLoopbackUrl(url), true, url);
  }
  for (const url of ["http://localhost.:7860/", "http://app.localhost/", "http://localtest.me/", "http://192.168.1.10/", "http://[::ffff:127.0.0.1]/", "ws://localhost/", "file:///etc/hosts", "localhost:7860"]) {
    assert.equal(isLoopbackUrl(url), false, url);
  }
});

test("private LAN grants accept only HTTP(S) private addresses and local names", () => {
  for (const host of ["10.0.0.1", "172.16.0.1", "172.31.255.254", "192.168.0.1", "[fc00::1]", "[fdff::1]",
    "ha.local", "HA.local", "homeassistant", "nas.lan", "nas.home.arpa"]) {
    assert.equal(isPrivateLanUrl(`https://${host}:8080/dashboard`), true, host);
  }
  for (const host of ["10.example.org", "172.15.0.1", "172.32.0.1", "100.64.0.1", "169.254.5.1",
    "[fe80::1]", "[::ffff:c0a8:114]", "[fc0::1]", "192.167.1.1", "localhost", "127.0.0.1", "printer.local.", "app.localhost", "ha.example.org", "local.example",
    "user@10.0.0.1", ":pw@10.0.0.1"]) {
    assert.equal(isPrivateLanUrl(`http://${host}/`), false, host);
  }
  assert.equal(isPrivateLanUrl("ws://192.168.1.20/"), false);
});

test("a .local name without a scheme opens over http", () => {
  assert.equal(resolveAddress("ha.local:8123", "duckduckgo"), "http://ha.local:8123");
  assert.equal(resolveAddress("https://ha.local", "duckduckgo"), "https://ha.local");
  assert.equal(resolveAddress("ha.local.example.org", "duckduckgo"), "https://ha.local.example.org");
});
