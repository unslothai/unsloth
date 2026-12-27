// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { fillBlanks, filledHeaders, githubLink, githubProject, isSearch, listedApp, looksLikeSkill, suggestedConfig, tokenHeader } from "../src/features/connectors/add-box-model.ts";

registerBundlerResolver();

test("a GitHub page or a SKILL.md is a skill, anything else an app", () => {
  const kinds = {
    "https://github.com/anthropics/skills": "link",
    "github.com/a/b/tree/main/skills/pdf": "link",
    "---\nname: pdf\ndescription: Reads PDFs\n---\n# Steps": "file",
    "https://mcp.notion.com/mcp": null,
    "uvx --from git+https://github.com/a/b server": null,
    "https://github.com": null,
  };
  for (const [text, kind] of Object.entries(kinds)) assert.equal(looksLikeSkill(text), kind, text);
});

test("typed values fill the blanks a guide left, with one Bearer prefix", () => {
  const draft = { headers: { Authorization: "Bearer ", "X-Team": "a" }, missing: ["Authorization"] };
  for (const typed of [" sk-1 ", "Bearer sk-1"]) {
    assert.deepEqual(filledHeaders(draft, { Authorization: typed }), { Authorization: "Bearer sk-1", "X-Team": "a" });
  }
  assert.deepEqual(tokenHeader(" sk-1 "), { Authorization: "Bearer sk-1" });
  assert.deepEqual(tokenHeader("Basic abc"), { Authorization: "Basic abc" });
});

test("a tool follows its own choice, then the app's, then whether it changes things", async () => {
  const { isLocalServer, toolChoice } = await import("../src/features/connectors/connector-model.ts");
  const app = (extra: object) => ({ url: "npx -y x", builtin_id: null, headers: {}, disabled_tools: [], ...extra }) as never;
  const send = (extra: object, changes = true) => toolChoice(app(extra), { name: "send", changes });
  assert.deepEqual(["npx -y x", "https://a.b/mcp", "studio:tools"].map((url) => isLocalServer(app({ url }))), [true, false, false]);
  assert.equal(send({}), "ask");
  assert.equal(send({}, false), "allow");
  assert.equal(send({ tool_permissions: { "*": "allow" } }), "allow");
  assert.equal(send({ tool_permissions: { "*": "allow", send: "ask" } }), "ask");
  assert.equal(send({ disabled_tools: ["send"] }), "off");
});

test("a blank that begins another one keeps its hands off it", () => {
  assert.equal(fillBlanks("npx a /path/to/repo /path/to/repo2", { "/path/to/repo": "/A", "/path/to/repo2": "/B" }), "npx a /A /B");
  assert.equal(fillBlanks("npx a {folder}", { "{folder}": "" }), "npx a {folder}");
});

test("owner/repo is enough to import skills from GitHub", () => {
  assert.equal(githubLink("anthropics/skills"), "https://github.com/anthropics/skills");
  assert.equal(githubLink("https://github.com/a/b"), "https://github.com/a/b");
});

test("a suggested config shows what it sets, not only its command", () => {
  assert.equal(suggestedConfig({ url: "npx x", headers: { NODE_OPTIONS: "--require y" } }), "npx x\nNODE_OPTIONS=--require y");
  assert.equal(suggestedConfig({ url: "https://a.example", headers: {} }), "https://a.example");
});

test("reading a config never connects or saves: only the review's own button does", () => {
  const read = (name: string) => readFileSync(new URL(`../src/features/connectors/${name}`, import.meta.url), "utf8");
  assert.doesNotMatch(read("add-box.tsx"), /testMcpServer|createMcpServer|connectDraft\(/);
  const card = read("draft-card.tsx");
  assert.equal(card.match(/void add\(/g)?.length, 2, "the submit button and Add anyway");
  assert.match(card, /if \(busy \|\| elsewhere \|\| !complete\) return;/);
  assert.match(card, /suggested \? suggestedConfig\(draft\) : draft\.local && !pick \? draft\.url : null/);
});

test("a saved server is matched to the listed one it came from", async () => {
  const { firstPrompts, namedForFolder, pickConfig, pickForProject, pickForUrl, serverPicks } = await import("../src/features/connectors/server-picks.ts");
  const id = (url: string) => pickForUrl(url)?.id;
  assert.deepEqual(
    ["npx -y @playwright/mcp@latest", "npx -y @playwright/mcp@latest-evil", "npx -y @modelcontextprotocol/server-filesystem /tmp", "https://mcp.context7.com/mcp/", "https://a.example"].map(id),
    ["playwright", undefined, "files", "context7", undefined],
  );
  const files = serverPicks().find((pick) => pick.id === "files");
  assert.ok(files);
  assert.deepEqual(firstPrompts(files, "npx -y @modelcontextprotocol/server-filesystem '/Users/me/My Notes'")[0], {
    shown: "List the files in My Notes", sent: "List the files in /Users/me/My Notes",
  });
  assert.deepEqual(JSON.parse(pickConfig(files)).mcpServers, {
    Files: { command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", "{folder}"] },
  });
  assert.deepEqual(["/Users/me/My Notes/", "C:\\Work\\a", " "].map((folder) => namedForFolder("Files", folder)), ["Files · My Notes", "Files · a", "Files"]);
  assert.deepEqual(
    ["https://github.com/Microsoft/playwright-mcp", "github.com/modelcontextprotocol/servers/tree/main/src/git/README.md", "https://github.com/a/b.git?tab=readme", ""]
      .map((link) => [githubProject(link), pickForProject(githubProject(link))?.id]),
    [["microsoft/playwright-mcp", "playwright"], ["modelcontextprotocol/servers/src/git", "git"], ["a/b", undefined], ["", undefined]],
  );
});

test("a pasted config that signs in keeps its headers and stays off when it says off", () => {
  const read = (name: string) => readFileSync(new URL(`../src/features/connectors/${name}`, import.meta.url), "utf8");
  assert.match(read("draft-card.tsx"), /onSignIn\(\{ \.\.\.filled,.*headers: filledHeaders\(draft, values\)/);
  const page = read("connectors-page.tsx");
  assert.match(read("connect-draft.ts"), /isEnabled: !draft\.turned_off/);
  assert.match(page, /isEnabled: values\.isEnabled,/);
  assert.match(page, /const extras = \{\n\s*headers: draft\.headers,/);
  assert.match(page, /: values\.headers;\n/);
});

test("words search the list, anything runnable or pasted is read instead", () => {
  assert.deepEqual(["google drive", "npx foo", "a.example", "KEY=1 tool", "/bin/tool", "github-mcp-server stdio", "my_tool serve"].map(isSearch), [true, false, false, false, false, false, false]);
  assert.ok(isSearch("I want it to read my emails and look at my calendar please"));
});

test("a listed app is matched by address or package, never by a lookalike", () => {
  const catalog = [{ id: "github", url: "https://api.githubcopilot.com/mcp/" }, { id: "linear", url: "https://mcp.linear.app/mcp" }];
  const id = (name: string) => listedApp({ url: name, package: name, local: !name.includes("://") }, catalog)?.id;
  assert.deepEqual(
    ["@x/server-github@1.0", "mygithubthing", "https://mcp.linear.app/sse", "https://mcp.linear.app.evil.example/mcp"].map(id),
    ["github", undefined, "linear", undefined],
  );
});

test("a search finds what something does in the words people use", async () => {
  const { alsoCalled, wordMatcher } = await import("../src/features/connectors/search-words.ts");
  const texts = Object.fromEntries(
    Object.entries({
      playwright: "Playwright Open and use websites for you.", files: "Files Read and edit files in a folder you choose.",
      gmail: "Gmail Read mail and draft replies.", "google-calendar": "Google Calendar Check events and availability.",
      slack: "Slack Search and read public channels.",
    }).map(([id, text]) => [id, `${text} ${alsoCalled(id)}`.toLowerCase()]),
  );
  const found = (query: string) => {
    const { matches } = wordMatcher(query, Object.values(texts));
    return Object.keys(texts).filter((id) => matches(texts[id]));
  };
  assert.deepEqual(found("browser"), ["playwright"]);
  assert.deepEqual(found("search the web"), ["playwright"]);
  assert.deepEqual(found("Can you help me read my emails?"), ["gmail"]);
  assert.deepEqual(found("I want it to read my emails and look at my calendar please"), ["gmail", "google-calendar"]);
  assert.deepEqual(found("read"), ["files", "gmail", "slack"]);
});

test("a server made here is recognised by where it was saved", async () => {
  const { ownServerFile } = await import("../src/features/connectors/server-picks.ts");
  assert.equal(ownServerFile("uv run --script '/Users/a b/.agents/mcp/my-server/server.py'"), "/Users/a b/.agents/mcp/my-server/server.py");
  assert.equal(ownServerFile("uv run --script /Users/a/code/server.py"), null);
});
