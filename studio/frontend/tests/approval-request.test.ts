// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { approvalRequest } from "../src/components/assistant-ui/approval-request.ts";
import { hasHiddenText, isLookalikeHost, reviewInline, reviewText } from "../src/lib/review-text.ts";

const BS = "\\";

test("every argument the server gets is on the card", () => {
  const cases: [string, Record<string, unknown>][] = [
    ["terminal", { command: "ls -la", timeout: "42s", surprise: "extra" }],
    ["terminal", { command: 5, surprise: "extra" }],
    ["python", { code: "print(1)", surprise: "extra" }],
    ["render_html", { code: "<p>hi</p>", title: "extra" }],
    ["edit_file", { path: "a.py", edits: [{ old_string: "one", new_string: "two" }, { old_string: "three", new_string: "four" }], dry: "extra" }],
    ["edit_file", { path: "a.py", edits: [{ old_string: "one", new_string: "two", replace_all: "yes" }] }],
    ["edit_file", { path: "a.py", content: "extra" }],
    ["web_search", { url: "https://example.com/page?q=1", query: "extra" }],
    ["web_search", { query: "llamas", count: "extra" }],
    ["web_search", { query: "llama ".repeat(50) }],
    ["edit_file", { path: "deep/".repeat(50), edits: [{ old_string: "one", new_string: "two" }] }],
    ["mcp__srv__send", { to: "someone", nested: { deep: "extra" } }],
  ];
  const leaves = (value: unknown): unknown[] =>
    value && typeof value === "object" ? Object.values(value).flatMap(leaves) : [value];
  for (const [tool, args] of cases) {
    const { subject, details, rest } = approvalRequest(tool, tool, args);
    const shown = [reviewInline(subject), details, rest].join("\n");
    for (const leaf of leaves(args)) {
      assert.ok(shown.includes(String(leaf)), `${tool} hides ${JSON.stringify(leaf)}`);
    }
  }
});

test("a number too long to parse is shown as the server gets it", () => {
  const text = '{"id":9007199254740993,"note":"1.0"}';
  const show = (tool: string, argsText: string) => approvalRequest(tool, tool, JSON.parse(argsText), argsText);
  assert.equal(show("mcp__srv__get", text).details, text);
  assert.equal(show("mcp__srv__get", '{"id": 42, "note": "1.0 9007199254740993"}').details.includes("\n"), true);
  const command = show("terminal", '{"command":"ls","timeout":9007199254740993}');
  assert.equal(command.details, "ls");
  assert.ok(command.rest.includes("9007199254740993"));
  assert.equal(approvalRequest("terminal", "", { command: "ls" }, '{"command":"ls \\"9007199254740993').rest, "", "digits in an unclosed string");
});

test("an edit reads as removed and added lines", () => {
  const { details, diff } = approvalRequest("edit_file", "", {
    path: "a.py",
    edits: [{ old_string: "a\r\nb", new_string: "c" }],
  });
  assert.equal(diff, true);
  assert.equal(details, "- a\n- b\n+ c");
});

test("the title names the host that is really fetched", () => {
  const open = (url: string) => approvalRequest("web_search", "", { url });
  assert.equal(open("https://good.example@evil.example/x").subject, "evil.example");
  assert.equal(approvalRequest("browser_navigate", "", { url: "https://good.example@evil.example/x" }).subject, "evil.example");
  assert.equal(approvalRequest("browser_navigate", "browser_navigate", { url: "out/report.html" }).kind, "tool");
  for (const url of ["//b\u00fccher.de/", "b\u00fccher.de"]) assert.equal(approvalRequest("browser_navigate", "", { url }).lookalike, true);
  for (const url of ["r\u00e9sum\u00e9.pdf", "r\u00e9sum\u00e9s/report.html", "./b\u00fccher.de", "/b\u00fccher.de/x"]) assert.equal(approvalRequest("browser_navigate", "", { url }).lookalike, false, url);
  assert.equal(approvalRequest("browser_navigate", "", { url: "b\u00fccher.de/report.html" }).lookalike, true);
  assert.equal(open("//evil.example:8443/x").subject, "evil.example:8443");
  assert.equal(open("docs.example.com/x").subject, "docs.example.com");
  assert.equal(open("https://docs.example.com").lookalike, false);
  assert.equal(open("https://\u0430pple.com").lookalike, true);
  assert.equal(isLookalikeHost("www.xn--pple-43d.com"), true);
});

test("nothing in a request can hide, reorder or overwrite the rest", () => {
  assert.equal(reviewText("a\u202Eb\u200Bc\u001B[2Kd\re\tf\r\ng"), `a${BS}u202eb${BS}u200bc${BS}u001b[2Kd${BS}u000de\tf${BS}u000d\ng`);
  assert.equal(hasHiddenText("ls\u202E"), true);
  assert.equal(hasHiddenText("ls\r"), true);
  assert.equal(hasHiddenText("printf 'a\r\nb'"), true);
  assert.equal(hasHiddenText("echo '👩‍💻 ❤️ می‌شود'\n\tok"), false);
});

test("a long name in a sentence stays on one line and keeps both ends", () => {
  const cut = reviewInline(`start\n${"x".repeat(500)}end`);
  assert.ok(cut.startsWith(`start${BS}nx`) && cut.includes("…") && cut.endsWith("xend"));
  assert.ok(cut.length <= 121);
  assert.equal(reviewInline("short"), "short");
});
