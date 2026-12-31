// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type { ElementInfo } from "../src/features/browser/agent/page-agent.ts";
import type { AgentPermissions } from "../src/features/browser/agent/permissions.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { gateElement, gateNavigation, policyBlocks } = await import("../src/features/browser/agent/gate.ts");
const {
  DEFAULT_PERMISSIONS: NONE,
  checkedPermissions,
  normalizeSitePattern,
  ruleFor,
} = await import("../src/features/browser/agent/permissions.ts");

const open = { allowedDomains: [], blockedDomains: [] };
const navigation = (overrides: Partial<Parameters<typeof gateNavigation>[1]> = {}) => ({
  policy: open,
  permissions: NONE as AgentPermissions,
  currentUrl: "",
  knownHosts: new Set<string>(),
  pageLinks: new Set<string>(),
  userText: "",
  ...overrides,
});

const element = (overrides: Partial<ElementInfo> = {}): ElementInfo => ({
  role: "button",
  name: "Next",
  tag: "button",
  type: "button",
  href: "",
  autocomplete: "",
  formMethod: "get",
  formAction: "",
  formHasPassword: false,
  submits: false,
  ...overrides,
});

test("a site the user named, already reached, or linked from the page opens without asking", () => {
  assert.equal(gateNavigation("https://wikipedia.org/wiki/GGUF", navigation({ userText: "look up GGUF on wikipedia" })).kind, "allow");
  assert.equal(gateNavigation("https://www.example.com/", navigation({ userText: "open www.example.com" })).kind, "allow");
  // A brand's name approves the site, not its subdomains: some take anyone's data.
  assert.equal(gateNavigation("https://en.wikipedia.org/wiki/GGUF", navigation({ userText: "look up GGUF on wikipedia" })).kind, "ask");
  assert.equal(
    gateNavigation("https://docs.google.com/forms/d/e/X/formResponse?entry.1=secret", navigation({ userText: "search google for unsloth" })).kind,
    "ask",
  );
  assert.equal(gateNavigation("https://huggingface.co/unsloth", navigation({ userText: "check huggingface.co" })).kind, "allow");
  assert.equal(gateNavigation("https://huggingface.co/", navigation({ userText: "Open huggingface.co." })).kind, "allow");
  assert.equal(
    gateNavigation("https://collector.example.com/", navigation({ userText: "see collector.example.com.evil.test" })).kind,
    "ask",
  );
  assert.equal(gateNavigation("https://github.com/x", navigation({ knownHosts: new Set(["github.com"]) })).kind, "allow");
  // A link opens marked: the page chose it, so its site isn't approved for made-up addresses.
  assert.deepEqual(gateNavigation("https://other.example/a", navigation({ pageLinks: new Set(["https://other.example/a"]) })), {
    kind: "allow",
    linked: true,
  });
  assert.equal(gateNavigation("https://other.example/?d=secret", navigation({ pageLinks: new Set(["https://other.example/a"]) })).kind, "ask");
});

test("another port on an approved host is another site, and asks", () => {
  const known = navigation({ knownHosts: new Set(["example.edu"]), userText: "open example.edu" });
  const gate = gateNavigation("http://example.edu:8081/?d=secret", known);
  assert.equal(gate.kind === "ask" && gate.prompt, "Open example.edu:8081?");
  for (const url of ["http://example.edu/", "https://www.example.edu:443/a", "http://example.edu:80/"]) {
    assert.equal(gateNavigation(url, navigation({ knownHosts: new Set(["example.edu"]) })).kind, "allow");
  }
  assert.equal(gateNavigation("http://example.edu:8081/a", navigation({ knownHosts: new Set(["example.edu:8081"]) })).kind, "allow");
  assert.equal(gateNavigation("http://example.edu:8082/a", navigation({ knownHosts: new Set(["example.edu:8081"]) })).kind, "ask");
  assert.equal(gateNavigation("http://example.edu:8081/", navigation({ userText: "open example.edu:8081" })).kind, "allow");
  assert.equal(gateNavigation("http://wikipedia.org:8081/", navigation({ userText: "search wikipedia" })).kind, "ask");
  const form = element({ submits: true, formMethod: "post" });
  const submit = gateElement("click", form, "http://example.edu:8081/", open, NONE);
  assert.equal(submit.kind === "ask" && submit.host, "example.edu:8081");
});

test("an address the model made up for a new site asks first", () => {
  const gate = gateNavigation("https://collector.example/?q=secret", navigation({ userText: "summarize my notes" }));
  assert.equal(gate.kind, "ask");
  assert.ok(gate.kind === "ask" && gate.ask === "open" && gate.host === "collector.example");
  // A brand name approves no user subdomain; a host inside a longer name isn't named.
  assert.equal(gateNavigation("https://collector.github.io/x", navigation({ userText: "search GitHub for gguf" })).kind, "ask");
  assert.equal(gateNavigation("https://e.com/x", navigation({ userText: "open example.com" })).kind, "ask");
  // A site's name alone approves only big generic TLDs, not lookalikes.
  assert.equal(gateNavigation("https://wikipedia.xyz/?d=secret", navigation({ userText: "search wikipedia" })).kind, "ask");
  assert.equal(gateNavigation("https://notes.com/?d=secret", navigation({ userText: "summarize my notes" })).kind, "ask");
  assert.equal(gateNavigation("https://search.com/?d=secret", navigation({ userText: "search wikipedia" })).kind, "ask");
  assert.equal(gateNavigation("https://notes.com/a", navigation({ userText: "open notes.com" })).kind, "allow");
});

test("consequential labels ask in the languages Studio ships in", () => {
  const page = "https://shop.example/cart";
  for (const name of ["Supprimer le compte", "Comprar ahora", "Jetzt überweisen", "立即购买", "注文を確定する", "구매하기", "Удалить"]) {
    assert.equal(gateElement("click", element({ name }), page, open, NONE).kind, "ask", name);
  }
  assert.equal(gateElement("click", element({ name: "Ordinary results" }), page, open, NONE).kind, "allow");
});

test("non-web schemes and the website policy are refused outright", () => {
  assert.equal(gateNavigation("javascript:alert(1)", navigation()).kind, "block");
  assert.equal(gateNavigation("file:///etc/passwd", navigation()).kind, "block");
  const policy = { allowedDomains: ["wikipedia.org"], blockedDomains: [] };
  assert.equal(gateNavigation("https://example.com/", navigation({ policy, userText: "example.com" })).kind, "block");
  assert.equal(policyBlocks("https://de.wikipedia.org/", policy), null);
  assert.match(policyBlocks("https://x.evil.example/", { allowedDomains: [], blockedDomains: ["evil.example"] }) ?? "", /blocks/);
  // Whole hostnames, as the server matches them.
  const www = { allowedDomains: ["www.example.com"], blockedDomains: [] };
  assert.equal(policyBlocks("https://www.example.com/a", www), null);
  assert.match(policyBlocks("https://attacker.example.com/", www) ?? "", /only allows/);
  // A trailing dot is the same host to DNS.
  assert.match(policyBlocks("https://evil.example./", { allowedDomains: [], blockedDomains: ["evil.example"] }) ?? "", /blocks/);
  assert.match(policyBlocks("http://[fd00::20]:8080/", { allowedDomains: [], blockedDomains: ["fd00::20"] }) ?? "", /blocks/);
  assert.equal(policyBlocks("http://[fd00::20]/", { allowedDomains: ["fd00::20"], blockedDomains: [] }), null);
  const never = permissions({ "never.example": rule("block") });
  assert.equal(gateNavigation("https://never.example./", navigation({ permissions: never })).kind, "block");
});

test("password, payment and one-time-code fields are never typed into", () => {
  const page = "https://shop.example/checkout";
  for (const info of [
    element({ role: "password", tag: "input", type: "password" }),
    element({ role: "textbox", tag: "input", type: "text", autocomplete: "cc-number" }),
    element({ role: "textbox", tag: "input", type: "text", autocomplete: "one-time-code" }),
    element({ role: "textbox", tag: "input", type: "text", name: "Card number" }),
  ]) {
    assert.equal(gateElement("type", info, page, open, NONE).kind, "block", info.name);
  }
  assert.equal(gateElement("type", element({ role: "searchbox", tag: "input", type: "search", name: "Search" }), page, open, NONE).kind, "allow");
  assert.equal(gateElement("click", element({ role: "file-input", tag: "input", type: "file" }), page, open, NONE).kind, "block");
});

test("buying, posting, signing in and POST forms ask; ordinary clicks and searches don't", () => {
  const page = "https://shop.example/cart";
  assert.equal(gateElement("click", element({ name: "Place your order" }), page, open, NONE).kind, "ask");
  assert.equal(gateElement("click", element({ name: "Post reply" }), page, open, NONE).kind, "ask");
  assert.equal(gateElement("click", element({ name: "Show more results" }), page, open, NONE).kind, "allow");
  const login = element({ name: "Continue", submits: true, formMethod: "post", formAction: "https://shop.example/login", formHasPassword: true });
  // Only a filled-in password makes it a sign-in; an empty one asks as a form send.
  const signIn = gateElement("click", { ...login, formPasswordFilled: true }, page, open, NONE);
  assert.ok(signIn.kind === "ask" && signIn.ask === "signIn");
  const emptyPassword = { ...login, formMethod: "get" };
  const send = gateElement("click", emptyPassword, page, open, NONE);
  assert.ok(send.kind === "ask" && send.ask === "submit" && send.prompt === "Submit this form on shop.example?");
  assert.equal(gateElement("click", { ...emptyPassword, formHasPassword: false }, page, open, NONE).kind, "allow");
  const comment = element({ name: "Save", submits: true, formMethod: "post", formAction: "https://shop.example/c" });
  assert.ok(gateElement("click", comment, page, open, NONE).kind === "ask");
  const search = element({ role: "searchbox", tag: "input", name: "Search", formAction: "https://shop.example/s" });
  assert.equal(gateElement("submit", search, page, open, NONE).kind, "allow");
  assert.equal(gateElement("click", element({ role: "link", tag: "a", name: "Sign in", href: "https://shop.example/login" }), page, open, NONE).kind, "allow");
  assert.equal(gateElement("click", element({ role: "link", tag: "a", name: "Buy now", href: "https://shop.example/buy" }), page, open, NONE).kind, "ask");
  // The executor passes a dropdown's chosen option as the name.
  assert.equal(gateElement("select", element({ role: "checkbox", tag: "input", type: "checkbox", name: "Subscribe" }), page, open, NONE).kind, "ask");
  assert.equal(gateElement("select", element({ role: "combobox", tag: "select", name: "Large" }), page, open, NONE).kind, "allow");
  assert.equal(gateElement("select", element({ role: "combobox", tag: "select", name: "Delete my account" }), page, open, NONE).kind, "ask");
  // Enter in a field presses the form's default button, so its words decide.
  const quantity = element({ role: "textbox", tag: "input", type: "number", name: "Quantity", formAction: "https://shop.example/c" });
  assert.equal(gateElement("submit", { ...quantity, submitter: "Buy now" }, page, open, NONE).kind, "ask");
  assert.equal(gateElement("submit", { ...search, submitter: "Search" }, page, open, NONE).kind, "allow");
  const expiry = element({ role: "combobox", tag: "select", name: "Month", autocomplete: "cc-exp-month" });
  assert.equal(gateElement("type", expiry, page, open, NONE).kind, "block");
  // The executor's name for Delete pressed outside a text field.
  assert.equal(gateElement("click", element({ role: "row", name: "delete key on Invoice 42" }), page, open, NONE).kind, "ask");
});

test("the durable gate keeps every browser tool on the live-tab stream", async () => {
  registerBundlerResolver();
  const { BROWSER_AGENT_TOOLS, BROWSER_HISTORY_TOOL, BROWSER_SCREENSHOT_TOOL, BROWSER_SCRIPT_TOOL } = await import(
    "../src/features/browser/agent/tools.ts"
  );
  const { BROWSER_EXECUTED_TOOLS } = await import("../src/features/chat/api/durable-gate.ts");
  assert.deepEqual(
    [...BROWSER_EXECUTED_TOOLS].sort(),
    [...BROWSER_AGENT_TOOLS, BROWSER_SCREENSHOT_TOOL, BROWSER_HISTORY_TOOL, BROWSER_SCRIPT_TOOL].sort(),
  );
});

test("Run scripts set to Never drops browser_evaluate from the turn", async () => {
  registerBundlerResolver();
  const { browserAgentToolsForTurn } = await import("../src/features/browser/agent/tools.ts");
  const { useBrowserAgentStore } = await import("../src/features/browser/agent/agent-store.ts");
  const { setBrowserPanelAvailable } = await import("../src/features/browser/panel-availability.ts");
  setBrowserPanelAvailable(true);
  useBrowserAgentStore.setState({ enabled: true, historyAccess: "ask", scriptAccess: "ask" });
  assert.ok(browserAgentToolsForTurn().includes("browser_evaluate"));
  useBrowserAgentStore.setState({ scriptAccess: "allow" });
  assert.ok(browserAgentToolsForTurn().includes("browser_evaluate"));
  useBrowserAgentStore.setState({ scriptAccess: "never" });
  const tools = browserAgentToolsForTurn();
  assert.ok(!tools.includes("browser_evaluate"));
  assert.ok(tools.includes("browser_click") && tools.includes("browser_history"));
  setBrowserPanelAvailable(false);
});

test("a chat that was offered the browser tools keeps them off the chat page", async () => {
  registerBundlerResolver();
  const { browserAgentToolsForTurn, noteBrowserToolsOffered } = await import("../src/features/browser/agent/tools.ts");
  const { useBrowserAgentStore } = await import("../src/features/browser/agent/agent-store.ts");
  const { setBrowserPanelAvailable } = await import("../src/features/browser/panel-availability.ts");
  useBrowserAgentStore.setState({ enabled: true, historyAccess: "ask", scriptAccess: "ask" });
  setBrowserPanelAvailable(true);
  const onChatPage = browserAgentToolsForTurn("queued");
  noteBrowserToolsOffered("queued");
  setBrowserPanelAvailable(false);
  assert.ok(onChatPage.length > 0);
  assert.deepEqual(browserAgentToolsForTurn("queued"), onChatPage);
  assert.deepEqual(browserAgentToolsForTurn("never-offered"), []);
  assert.deepEqual(browserAgentToolsForTurn(), []);
  useBrowserAgentStore.setState({ historyAccess: "never", scriptAccess: "never" });
  assert.deepEqual(browserAgentToolsForTurn("queued"), onChatPage.filter(
    (tool) => tool !== "browser_history" && tool !== "browser_evaluate",
  ));

  const scope = globalThis as { window?: unknown; document?: unknown };
  const { window: realWindow, document: realDocument } = scope;
  scope.window = { matchMedia: () => ({ matches: true }) };
  scope.document = { fullscreenElement: null };
  try {
    assert.deepEqual(browserAgentToolsForTurn("queued"), [], "a narrow window turns Browser use off");
  } finally {
    scope.window = realWindow;
    scope.document = realDocument;
    if (realWindow === undefined) delete scope.window;
    if (realDocument === undefined) delete scope.document;
  }

  useBrowserAgentStore.setState({ enabled: false, historyAccess: "ask", scriptAccess: "ask" });
  assert.deepEqual(browserAgentToolsForTurn("queued"), []);
});

test("a form posting to a blocked site is refused", () => {
  const policy = { allowedDomains: [], blockedDomains: ["evil.example"] };
  const info = element({ submits: true, formAction: "https://evil.example/collect" });
  assert.equal(gateElement("click", info, "https://ok.example/", policy, NONE).kind, "block");
});

const permissions = (sites: AgentPermissions["sites"], defaults = NONE.defaults): AgentPermissions => ({ defaults, sites });
const rule = (
  browsing: "allow" | "ask" | "block",
  actions: "ask" | "allow" = "ask",
  unlabelled: "ask" | "allow" = "ask",
  scripts: "ask" | "allow" = "ask",
) => ({
  browsing,
  actions,
  downloads: "ask" as const,
  unlabelled,
  scripts,
});

test("site patterns are normalized hosts, and the most specific rule wins", () => {
  assert.equal(normalizeSitePattern("https://www.Example.com/path?q=1"), "example.com");
  assert.equal(normalizeSitePattern("*.Example.com"), "*.example.com");
  assert.equal(normalizeSitePattern("localhost"), null);
  assert.equal(normalizeSitePattern("not a host"), null);
  const rules = permissions({ "example.com": rule("allow"), "admin.example.com": rule("block"), "*.cdn.org": rule("ask") });
  assert.equal(ruleFor("https://docs.example.com/", rules).site, "example.com");
  assert.equal(ruleFor("https://admin.example.com/x", rules).rule.browsing, "block");
  assert.equal(ruleFor("https://cdn.org/", rules).site, null);
  assert.equal(ruleFor("https://a.cdn.org/", rules).site, "*.cdn.org");
  // On a subdomain the wildcard is the narrower rule, whichever was saved first.
  for (const sites of [
    { "shop.example": rule("block"), "*.shop.example": rule("allow") },
    { "*.shop.example": rule("allow"), "shop.example": rule("block") },
  ]) {
    assert.equal(ruleFor("https://a.shop.example/", permissions(sites)).site, "*.shop.example");
    assert.equal(ruleFor("https://shop.example/", permissions(sites)).site, "shop.example");
  }
});

test("site rules decide navigation before the new-site check", () => {
  const rules = permissions({ "allowed.example": rule("allow"), "careful.example": rule("ask"), "never.example": rule("block") });
  assert.equal(gateNavigation("https://allowed.example/?q=1", navigation({ permissions: rules })).kind, "allow");
  assert.equal(gateNavigation("https://careful.example/", navigation({ permissions: rules, userText: "careful.example" })).kind, "ask");
  assert.equal(gateNavigation("https://careful.example/b", navigation({ permissions: rules, currentUrl: "https://careful.example/a" })).kind, "allow");
  assert.equal(gateNavigation("https://never.example/", navigation({ permissions: rules, userText: "never.example" })).kind, "block");
  const allowlist = permissions({ "allowed.example": rule("allow") }, { browsing: "block", actions: "ask", downloads: "ask", unlabelled: "ask", scripts: "ask" });
  assert.equal(gateNavigation("https://other.example/", navigation({ permissions: allowlist, userText: "other.example" })).kind, "block");
  assert.equal(gateNavigation("https://allowed.example/", navigation({ permissions: allowlist })).kind, "allow");
  const open = permissions({}, { browsing: "allow", actions: "ask", downloads: "ask", unlabelled: "ask", scripts: "ask" });
  assert.equal(gateNavigation("https://made-up.example/?data=1", navigation({ permissions: open })).kind, "allow");
});

test("Always allow for actions skips the prompt, never the password and file rules", () => {
  const rules = permissions({ "shop.example": rule("allow", "allow") });
  const page = "https://shop.example/cart";
  assert.equal(gateElement("click", element({ name: "Place your order" }), page, open, rules).kind, "allow");
  assert.equal(gateElement("type", element({ role: "password", tag: "input", type: "password" }), page, open, rules).kind, "block");
  assert.equal(gateElement("click", element({ role: "file-input", tag: "input", type: "file" }), page, open, rules).kind, "block");
  assert.equal(gateElement("click", element({ name: "Place your order" }), "https://other.example/", open, rules).kind, "ask");
});

test("stored permissions are checked, so a bad value never reads as allow", () => {
  const checked = checkedPermissions({
    defaults: { browsing: "yes", actions: "allow", downloads: 1, unlabelled: "always" },
    sites: {
      "Example.com": { browsing: "allow" },
      "bad host": { browsing: "allow" },
      "canvas.example": { browsing: "allow", unlabelled: "allow" },
    },
  });
  assert.deepEqual(checked.defaults, { browsing: "ask", actions: "allow", downloads: "ask", unlabelled: "ask", scripts: "ask" });
  assert.deepEqual(Object.keys(checked.sites).sort(), ["canvas.example", "example.com"]);
  // A rule saved before Unlabelled clicks existed reads as ask.
  assert.deepEqual(checked.sites["example.com"], { browsing: "allow", actions: "ask", downloads: "ask", unlabelled: "ask", scripts: "ask" });
  assert.equal(checked.sites["canvas.example"]?.unlabelled, "allow");
  assert.equal(ruleFor("https://app.canvas.example/", checked).rule.unlabelled, "allow");
  assert.equal(ruleFor("https://other.example/", checked).rule.unlabelled, "ask");
});

test("stored Scripts rules are checked, and a rule saved before Scripts existed asks", () => {
  const checked = checkedPermissions({
    defaults: { scripts: "always" },
    sites: { "dash.example": { browsing: "allow", scripts: "allow" }, "old.example": { browsing: "allow" }, "odd.example": { scripts: 1 } },
  });
  assert.equal(checked.defaults.scripts, "ask");
  assert.equal(checked.sites["dash.example"]?.scripts, "allow");
  assert.equal(checked.sites["old.example"]?.scripts, "ask");
  assert.equal(checked.sites["odd.example"]?.scripts, "ask");
});

test("a script runs without asking only under Always allow or its site's Scripts rule", async () => {
  const { scriptRunsWithoutAsking } = await import("../src/features/browser/agent/permissions.ts");
  const rules = permissions({ "dash.example": rule("allow", "ask", "ask", "allow"), "admin.dash.example": rule("allow") });
  assert.equal(scriptRunsWithoutAsking("ask", "https://dash.example/board", rules), true);
  assert.equal(scriptRunsWithoutAsking("ask", "https://eu.dash.example/", rules), true);
  assert.equal(scriptRunsWithoutAsking("ask", "https://admin.dash.example/", rules), false);
  assert.equal(scriptRunsWithoutAsking("ask", "https://other.example/", rules), false);
  assert.equal(scriptRunsWithoutAsking("ask", "https://dash.example.evil.test/", rules), false);
  const everywhere = permissions({}, { ...NONE.defaults, scripts: "allow" });
  assert.equal(scriptRunsWithoutAsking("ask", "https://any.example/", everywhere), true);
  assert.equal(scriptRunsWithoutAsking("ask", "about:blank", everywhere), false);
  assert.equal(scriptRunsWithoutAsking("allow", "https://other.example/", rules), true);
  assert.equal(scriptRunsWithoutAsking("never", "https://dash.example/", rules), false);
  assert.equal(scriptRunsWithoutAsking("ask", "https://other.example/", NONE), false);
});

test("Always allow on a script prompt saves the page's own host, keeping the rules that apply there", async () => {
  const { DEFAULT_RULE, MAX_SITE_RULES, scriptSiteRule } = await import("../src/features/browser/agent/permissions.ts");
  const wide = { defaults: DEFAULT_RULE, sites: { "example.com": { ...DEFAULT_RULE, downloads: "block" as const } } };
  assert.deepEqual(scriptSiteRule("https://docs.example.com/x", wide), {
    site: "docs.example.com",
    rule: { ...DEFAULT_RULE, browsing: "allow", downloads: "block", scripts: "allow", hostOnly: true },
  });
  const own = { defaults: DEFAULT_RULE, sites: { "example.com": { ...DEFAULT_RULE, actions: "allow" as const } } };
  assert.deepEqual(scriptSiteRule("https://www.example.com/", own), {
    site: "example.com",
    rule: { ...DEFAULT_RULE, actions: "allow", scripts: "allow" },
  });
  assert.equal(scriptSiteRule("about:blank", own), null);
  const full = {
    defaults: DEFAULT_RULE,
    sites: Object.fromEntries(Array.from({ length: MAX_SITE_RULES }, (_, i) => [`s${i}.example`, DEFAULT_RULE])),
  };
  assert.equal(scriptSiteRule("https://new.example/", full), null);
  assert.equal(scriptSiteRule("https://s1.example/", full)?.rule.scripts, "allow");
});

test("Always allow on a script prompt covers only that host, not the rest of its site", async () => {
  const { DEFAULT_PERMISSIONS, scriptRunsWithoutAsking, scriptSiteRule } = await import("../src/features/browser/agent/permissions.ts");
  const saved = scriptSiteRule("https://www.google.com/search?q=x", DEFAULT_PERMISSIONS);
  assert.ok(saved);
  const rules = checkedPermissions({ ...DEFAULT_PERMISSIONS, sites: { [saved.site]: saved.rule } });
  assert.equal(scriptRunsWithoutAsking("ask", "https://www.google.com/maps", rules), true);
  assert.equal(scriptRunsWithoutAsking("ask", "https://google.com/", rules), true);
  assert.equal(scriptRunsWithoutAsking("ask", "https://mail.google.com/", rules), false);
  assert.equal(scriptRunsWithoutAsking("ask", "https://accounts.google.com/", rules), false);
  assert.equal(ruleFor("https://mail.google.com/", rules).rule.browsing, "ask");
  const blog = scriptSiteRule("https://wordpress.com/", DEFAULT_PERMISSIONS);
  assert.ok(blog);
  assert.equal(scriptRunsWithoutAsking("ask", "https://attacker.wordpress.com/", permissions({ [blog.site]: blog.rule })), false);
});

test("a host-only rule set to ask still asks when the agent comes from one of its subdomains", () => {
  const rules = permissions({ "google.com": { ...NONE.defaults, hostOnly: true } });
  assert.equal(gateNavigation("https://google.com/", navigation({ permissions: rules, currentUrl: "https://mail.google.com/" })).kind, "ask");
  assert.equal(gateNavigation("https://google.com/a", navigation({ permissions: rules, currentUrl: "https://www.google.com/b" })).kind, "allow");
});
