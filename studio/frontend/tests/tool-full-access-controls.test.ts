// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";
import { hasChatFullAccess, withChatFullAccess, type ChatFullAccessGrant } from "../src/features/chat/utils/chat-full-access.ts";
import { alwaysAllowableApp } from "../src/features/computer-use/summary.ts";
import { approvalRequest } from "../src/components/assistant-ui/approval-request.ts";
import { splitMcpToolName } from "../src/features/chat/utils/mcp-tool-name.ts";
import * as reviewText from "../src/lib/review-text.ts";
import { formatBytes } from "../src/features/hub/lib/format.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";

const approvals = loadWithStubs<typeof import("../src/features/chat/utils/always-allow-storage.ts")>(
  new URL("../src/features/chat/utils/always-allow-storage.ts", import.meta.url),
  {}, { relativePassthrough: true },
);

type Node = StubElement;
function descendants(node: unknown): Node[] {
  if (Array.isArray(node)) return node.flatMap(descendants);
  if (!node || typeof node !== "object" || !("props" in node)) return [];
  const element = node as Node;
  return [element, ...descendants(element.props.children)];
}

function label(node: Node): unknown {
  return descendants(node).map((child) => child.props.children).find((children) => typeof children === "string") as string | undefined;
}

function harness({ owner = true, disclosure = false, quoted = false, paid = false, grantedThread = "", scopedFull = false, approvalFor = "", alwaysAllowed = [] as string[] } = {}) {
  const shortcuts: Array<{ enabled: boolean; run: (event?: unknown) => void }> = [];
  const armedFor: Array<string | null> = [];
  let mayApprove = true;
  const requests: unknown[][] = [], grants: ChatFullAccessGrant[] = [], alwaysApps: string[] = [], askBeforePaid: boolean[] = [];
  const values: unknown[] = [];
  let index = 0, epoch = 0;
  let effects: Array<() => void> = [];
  let answer: () => Promise<boolean> = async () => true;
  const confirmation = {
    approvalId: "approval-a", sessionId: "project-shared", threadId: "chat-a",
    runId: "run-a", autoAllowKey: "project-shared:chat-a", toolName: approvalFor as string | undefined,
    ...(quoted ? { quoted } : {}),
    ...(disclosure ? { imageDisclosure: { size_bytes: 1, server: "remote", tool: "view", destination: "outside" } } : {}),
    ...(paid ? { paidPicture: { model: "GPT Image", provider: "OpenAI", limit: 10 } } : {}),
  };
  const state = {
    toolConfirmations: { call: confirmation } as Record<string, typeof confirmation>,
    permissionMode: scopedFull ? "full" : "ask",
    chatFullAccessPreviousMode: scopedFull ? "ask" : null,
    bypassPermissions: scopedFull,
    confirmToolCalls: !scopedFull,
    deepResearchEnabled: false,
    chatPermissionChoiceVersion: 0,
    chatFullAccessGrants: grantedThread ? { other: { runId: "other", threadId: grantedThread, sessionId: "project-shared" } } : {},
    alwaysAllowToolsBySession: new Map([["project-shared:chat-a", new Map(alwaysAllowed.map((tool): [string, string] => [tool, ""]))]]),
    allowToolAlways: (..._args: unknown[]) => { assert.ok(!paid, "a paid card remembers the setting, not the tool"); },
    grantChatFullAccess: (grant: ChatFullAccessGrant) => { grants.push(grant); },
    clearToolConfirmation: (id: string) => { delete state.toolConfirmations[id]; },
  };
  const store = Object.assign((selector: (s: typeof state) => unknown) => selector(state), { getState: () => state });
  const module = loadWithStubs<{ ToolConfirmationControls: (props: unknown) => Node }>(
    new URL("../src/components/assistant-ui/tool-confirmation-controls.tsx", import.meta.url), {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useCallback: (fn: unknown) => fn,
        useId: () => "id",
        useEffect: (effect: () => void) => { effects.push(effect); },
        useRef: (value: unknown) => ({ current: value }),
        useState: (initial: unknown) => {
          const slot = index++;
          if (!(slot in values)) values[slot] = initial;
          return [values[slot], (next: unknown) => { values[slot] = next; }];
        },
      },
      "@/features/chat/utils/mcp-tool-name": { mcpToolFromProvenance: () => undefined, mcpServerFromProvenance: () => undefined, splitMcpToolName },
      "@/features/chat/mcp-tool-permission": { alwaysAllowMcpTool: async () => {} },
      "@/components/ui/button": { Button: "Button" },
      "@/components/approval-card": {
        ApprovalActions: "Actions", ApprovalCard: "Card", ApprovalDetails: "Details", ApprovalKey: "Key", ApprovalSentence: "Sentence", ApprovalWarning: "Warning",
        swallowKey: () => {}, useTypingInField: () => false,
        useArmedApproval: (_card: unknown, request: string | null) => { armedFor.push(request); return { armed: mayApprove, mayApprove: () => mayApprove }; },
      },
      "./approval-request": { approvalRequest },
      "./tool-code-cell": { CopyBtn: "Copy", DownloadBtn: "Download" },
      "@/features/chat/attachment-content": { attachmentTextLanguage: (name: string) => name.split(".").pop() },
      "@/lib/review-text": reviewText,
      "@/lib/internet-icon": { InternetGlyph: "Icon" },
      "@/lib/plug-icon": { ConnectorPlugIcon: "plug" },
      "@/lib/wrench-icon": { WrenchIcon: "wrench" },
      "@hugeicons/core-free-icons": {},
      "@/components/ui/dropdown-menu": {
        DropdownMenu: "Menu", DropdownMenuContent: "MenuContent", DropdownMenuItem: "MenuItem", DropdownMenuTrigger: "MenuTrigger",
      },
      "@/lib/chevron-icons": { ChevronDownStandardIcon: "chevron" },
      "@hugeicons/react": { HugeiconsIcon: "Icon" },
      "@/components/ui/alert-dialog": { AlertDialog: "Dialog" },
      "@/features/auth": { getAuthSessionEpoch: () => epoch },
      "@/features/auth/account-session": { useFullAccessAllowed: () => owner },
      "@/features/hub": { formatBytes },
      "@/features/chat/permission-mode-select": { FullAccessConfirmContent: "FullAccessWarning" },
      "@/features/chat/utils/chat-full-access": { hasChatFullAccess, withChatFullAccess },
      "@/features/chat/utils/always-allow-storage": approvals,
      "@/features/chat/api/chat-api": {
        resolveToolConfirmation: async (...args: unknown[]) => { requests.push(args); return answer(); },
        ToolApprovalGoneError: class Gone extends Error {},
      },
      "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: store },
      "@/features/chat/stores/create-image-store": {
        useCreateImageStore: { getState: () => ({ setAskBeforePaid: (ask: boolean) => askBeforePaid.push(ask) }) },
      },
      "@/features/computer-use/summary": { COMPUTER_USE_TOOL: "computer", alwaysAllowableApp },
      "@/features/computer-use/store": {
        alwaysAllowComputerUseApp: async (app: string) => { alwaysApps.push(app); },
      },
      "@/lib/shield-alert-icon": { ShieldAlertGlyph: "Icon" },
      "@/i18n": {
        useT: () => (key: string, values?: Record<string, string>) =>
          values ? `${key} ${Object.values(values).join(",")}` : key,
      },
      "@/features/settings": {
        COMPOSER_INPUT_SELECTOR: "textarea", isSurfaceBackgrounded: () => false, useShortcut: (_id: string, run: () => void, options: { enabled: boolean }) => { shortcuts.push({ ...options, run }); },
        useShortcutLabel: () => null,
      },
      "@/features/chat/side-chat-focus": { useChatShortcutClaims: () => () => true },
      "@/features/chat": {
        useChatActive: () => true,
        useChatNavigationStore: (selector: (s: unknown) => unknown) => selector({ selectionActive: false }),
      },
    },
  );
  const render = (toolName = "terminal", args?: unknown, argsText?: string) => {
    if (!approvalFor) confirmation.toolName = toolName;
    index = 0;
    effects = [];
    const tree = module.ToolConfirmationControls({ toolCallId: "call", toolName, args, argsText, result: undefined, status: { type: "running" } });
    return descendants(tree);
  };
  const get = (nodes: Node[], type: string, text?: string) => {
    const element = nodes.find((node) => node.type === type && (text === undefined || label(node) === text));
    assert.ok(element, `missing ${text ?? type}`);
    return element;
  };
  return {
    render, get, requests, shortcuts, armedFor, grants, state, alwaysApps, askBeforePaid,
    setAnswer: (next: () => Promise<boolean>) => { answer = next; },
    setMayApprove: (next: boolean) => { mayApprove = next; },
    changeAccount: () => { epoch += 1; },
    runEffects: () => { for (const effect of effects) effect(); },
  };
}

async function settle() { await new Promise((resolve) => setTimeout(resolve, 0)); }
function click(node: Node, prop = "onClick") { (node.props[prop] as () => void)(); }
function controls(nodes: Node[]) {
  return nodes.filter((node) => node.type === "Button" || node.type === "MenuItem").map((node) => node.props["aria-label"] ?? label(node)).join("|");
}

test("the shortcut opens the existing warning and cancel grants nothing", async () => {
  const h = harness();
  click(h.get(h.render(), "MenuItem", "Full Access"));
  const nodes = h.render();
  assert.equal(h.get(nodes, "Dialog").props.open, true);
  assert.equal(h.requests.length, 0);
  click(h.get(nodes, "FullAccessWarning"), "onClose");
  await settle();
  assert.equal(h.get(h.render(), "Dialog").props.open, false);
  assert.deepEqual(h.requests, []);
  assert.deepEqual(h.grants, []);
});

test("Turn on upgrades the parked call before recording a grant for that chat", async () => {
  const h = harness();
  click(h.get(h.render(), "MenuItem", "Full Access"));
  click(h.get(h.render(), "FullAccessWarning"), "onConfirm");
  assert.deepEqual(h.grants, [], "a pending POST is not a grant");
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", true]]);
  assert.deepEqual(h.grants, [{ runId: "run-a", sessionId: "project-shared", threadId: "chat-a" }]);
});

test("server failure or an unacknowledged legacy upgrade never records Full access", async () => {
  for (const answer of [async () => false, async () => { throw new Error("offline"); }]) {
    const h = harness();
    h.setAnswer(answer);
    click(h.get(h.render(), "MenuItem", "Full Access"));
    click(h.get(h.render(), "FullAccessWarning"), "onConfirm");
    await settle();
    assert.deepEqual(h.grants, []);
    assert.ok(h.state.toolConfirmations.call);
  }
});

test("a delayed acknowledgment cannot grant the next signed-in account", async () => {
  const h = harness();
  let finish!: (ok: boolean) => void;
  h.setAnswer(() => new Promise((resolve) => { finish = resolve; }));
  click(h.get(h.render(), "MenuItem", "Full Access"));
  click(h.get(h.render(), "FullAccessWarning"), "onConfirm");
  h.changeAccount();
  finish(true);
  await settle();
  assert.deepEqual(h.grants, []);
});

test("restricted accounts and explicit image disclosure never offer the shortcut", () => {
  for (const options of [{ owner: false }, { disclosure: true }]) {
    const h = harness(options);
    const nodes = h.render();
    assert.ok(!nodes.some((node) => node.type === "MenuItem" && label(node) === "Full Access"));
  }
});

test("already parked calls upgrade only within the confirmed chat", async () => {
  const own = harness({ grantedThread: "chat-a" });
  own.render(); own.runEffects(); await settle();
  assert.deepEqual(own.requests, [["project-shared", "approval-a", "allow", true]]);
  const other = harness({ grantedThread: "chat-b" });
  other.render(); other.runEffects(); await settle();
  assert.deepEqual(other.requests, []);
  const image = harness({ grantedThread: "chat-a", disclosure: true });
  image.render(); image.runEffects(); await settle();
  assert.deepEqual(image.requests, [], "Full access cannot auto-share an attached image");
});

test("a quoted call waits for a press on its own card", async () => {
  for (const options of [{ alwaysAllowed: ["python"] }, { grantedThread: "chat-a" }]) {
    const plain = harness({ approvalFor: "python", ...options });
    plain.render("python"); plain.runEffects(); await settle();
    assert.equal(plain.requests.length, 1);
    const h = harness({ approvalFor: "python", quoted: true, ...options });
    const nodes = h.render("python");
    h.runEffects(); await settle();
    assert.deepEqual(h.requests, []);
    assert.equal(controls(nodes), "networkRequest.deny|approvalCard.allowOnce");
    assert.ok(nodes.some((node) => node.props["data-slot"] === "quoted-call"));
  }
  for (const quoted of [false, true]) {
    const h = harness({ quoted });
    h.render("python");
    assert.deepEqual(h.shortcuts.map((shortcut) => shortcut.enabled), [!quoted, !quoted]);
  }
});

test("a different chat's scoped Full Access does not hide this card's shortcut", () => {
  const h = harness({ grantedThread: "chat-b", scopedFull: true });
  assert.ok(h.get(h.render(), "MenuItem", "Full Access"));
  assert.deepEqual(h.requests, []);
});


test("a newer explicit permission choice wins over a delayed Full Access acknowledgment", async () => {
  for (const mode of ["ask", "off"]) {
    const h = harness();
    let finish!: (ok: boolean) => void;
    h.setAnswer(() => new Promise((resolve) => { finish = resolve; }));
    click(h.get(h.render(), "MenuItem", "Full Access"));
    click(h.get(h.render(), "FullAccessWarning"), "onConfirm");
    h.state.chatPermissionChoiceVersion += 1;
    h.state.permissionMode = mode;
    finish(true);
    await settle();
    assert.deepEqual(h.grants, []);
    assert.equal(h.state.permissionMode, mode);
  }
});

test("a computer call offers Allow and Deny but never Always allow", async () => {
  const h = harness();
  h.state.alwaysAllowToolsBySession.set("project-shared:chat-a", new Map([["computer", ""]]));
  const nodes = h.render("computer");
  h.runEffects();
  await settle();
  assert.deepEqual(h.requests, []);
  assert.equal(controls(nodes), "networkRequest.deny|browser.agent.allow|More ways to allow|Full Access");
  assert.ok(nodes.some((node) => node.type === "Warning" && node.props.children === "computerUse.approval.note"));
});

test("Always allow is its own button, with Full Access behind its chevron", async () => {
  const h = harness();
  const remembered: unknown[][] = [];
  h.state.allowToolAlways = (...args: unknown[]) => { remembered.push(args); };
  const nodes = h.render();
  assert.equal(controls(nodes), "networkRequest.always|More ways to allow|Full Access|networkRequest.deny|approvalCard.allowOnce");
  click(h.get(nodes, "Button", "networkRequest.always"));
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
  assert.deepEqual(remembered, [["project-shared:chat-a", "terminal", undefined]]);
  assert.deepEqual(h.alwaysApps, []);
  assert.equal(controls(harness({ owner: false }).render()), "networkRequest.always|networkRequest.deny|approvalCard.allowOnce");
  assert.equal(controls(harness({ disclosure: true }).render()), "networkRequest.deny|approvalCard.shareOnce");
});

test("a permission level picked while Always allow is being sent wins over it", async () => {
  for (const picked of [true, false]) {
    const h = harness();
    const remembered: unknown[][] = [];
    h.state.allowToolAlways = (...args: unknown[]) => { remembered.push(args); };
    let finish!: (ok: boolean) => void;
    h.setAnswer(() => new Promise((resolve) => { finish = resolve; }));
    click(h.get(h.render(), "Button", "networkRequest.always"));
    if (picked) h.state.chatPermissionChoiceVersion += 1;
    finish(true);
    await settle();
    assert.equal(remembered.length, picked ? 0 : 1);
  }
});

test("Ask in another window wins even before the first Always allow finishes", async () => {
  installLocalStorageFake();
  const h = harness();
  const remembered: unknown[][] = [];
  h.state.allowToolAlways = (...args: unknown[]) => { remembered.push(args); };
  let finish!: (ok: boolean) => void;
  h.setAnswer(() => new Promise((resolve) => { finish = resolve; }));
  click(h.get(h.render(), "Button", "networkRequest.always"));
  approvals.forgetAlwaysAllowed(new Map(), ["chat-a"]);
  finish(true);
  await settle();
  assert.equal(h.requests.length, 1);
  assert.deepEqual(remembered, []);
});

test("an app new to the chat can be always allowed from its card, a risky call cannot", async () => {
  const h = harness();
  h.state.permissionMode = "auto";
  Object.assign(h.state.toolConfirmations.call, { computerUse: { risks: [], apps: ["Safari"] } });
  const nodes = h.render("computer");
  assert.ok(nodes.some((node) => node.type === "Warning" && String(node.props.children).includes("computerUse.approval.because")));
  click(h.get(nodes, "Button", "computerUse.approval.alwaysAllowApp Safari"));
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
  assert.deepEqual(h.alwaysApps, ["Safari"]);

  const risky = harness();
  risky.state.permissionMode = "auto";
  Object.assign(risky.state.toolConfirmations.call, { computerUse: { risks: ["Terminal is a terminal"], apps: [] } });
  const riskyNodes = risky.render("computer");
  assert.equal(controls(riskyNodes), "networkRequest.deny|browser.agent.allow|More ways to allow|Full Access");

  const asking = harness();
  Object.assign(asking.state.toolConfirmations.call, { computerUse: { risks: [], apps: ["Safari"] } });
  assert.equal(asking.render("computer").some((node) => String(node.props.children).startsWith("computerUse.approval.alwaysAllowApp")), false);
  click(asking.get(asking.render("computer"), "Button", "browser.agent.allow"));
  await settle();
  assert.deepEqual(asking.alwaysApps, []);
});

test("an approval parked on a card still drawn for another tool is neither answered nor offered", async () => {
  // The approval can arrive before a reused card redraws for its tool.
  const allowed = harness({ alwaysAllowed: ["terminal"] });
  allowed.render(); allowed.runEffects(); await settle();
  assert.deepEqual(allowed.requests, [["project-shared", "approval-a", "allow", false]], "Always allow answers its own tool");
  for (const options of [{ alwaysAllowed: ["terminal"] }, { grantedThread: "chat-a" }, {}]) {
    const h = harness({ ...options, approvalFor: "python" });
    const nodes = h.render();
    h.runEffects(); await settle();
    assert.deepEqual(h.requests, []);
    assert.ok(!nodes.some((node) => node.type === "Button"));
  }
});

test("an app's Always allow asks again once the app's connection changed", async () => {
  for (const [mcpConnection, answered] of [["conn-a", true], ["conn-b", false]] as const) {
    const h = harness({ approvalFor: "mcp__srv__whoami" });
    h.state.alwaysAllowToolsBySession.set("project-shared:chat-a", new Map([["mcp__srv__whoami", "conn-a"]]));
    Object.assign(h.state.toolConfirmations.call, { mcpConnection });
    const nodes = h.render("mcp__srv__whoami");
    h.runEffects(); await settle();
    assert.deepEqual(h.requests, answered ? [["project-shared", "approval-a", "allow", false]] : []);
    assert.equal(nodes.some((node) => node.type === "Button"), !answered, mcpConnection);
  }
});

test("the card leaves an automatic decision in flight alone and offers retry after failure", async () => {
  const h = harness({ alwaysAllowed: ["python"] });
  Object.assign(h.state.toolConfirmations.call, { rememberedApproval: "pending" });
  assert.deepEqual(h.render("python"), []);
  h.runEffects();
  assert.deepEqual(h.requests, []);

  Object.assign(h.state.toolConfirmations.call, { rememberedApproval: "retry" });
  const nodes = h.render("python");
  h.runEffects();
  assert.deepEqual(h.requests, []);
  assert.ok(h.get(nodes, "p", "networkRequest.failed"));
  click(h.get(nodes, "Button", "approvalCard.allowOnce"));
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
});

test("a card for paid pictures names the bill, always waits for a click and Always allow turns the question off", async () => {
  // Neither Full access for the chat nor an earlier Always allow of the tool answers it.
  const h = harness({ paid: true, scopedFull: true, grantedThread: "chat-a", approvalFor: "generate_image", alwaysAllowed: ["generate_image"] });
  const nodes = h.render("generate_image");
  h.runEffects();
  await settle();
  assert.deepEqual(h.requests, []);
  assert.equal(controls(nodes), "networkRequest.always|networkRequest.deny|browser.agent.allow");
  assert.ok(nodes.some((node) => node.props["data-slot"] === "paid-picture-ask" && node.props.children === "paidPicture.ask GPT Image,OpenAI,10"));
  click(h.get(nodes, "Button", "networkRequest.always"));
  await settle();
  assert.deepEqual(h.requests.map((request) => request[2]), ["allow"]);
  assert.deepEqual(h.askBeforePaid, [false]);

  const once = harness({ paid: true, approvalFor: "generate_image" });
  click(once.get(once.render("generate_image"), "Button", "browser.agent.allow"));
  await settle();
  assert.deepEqual(once.askBeforePaid, []);
});

test("the approve key answers only once the whole request was in view", async () => {
  const h = harness();
  h.setMayApprove(false);
  h.render("terminal", { command: "ls" });
  h.shortcuts[0].run();
  await settle();
  assert.deepEqual(h.requests, []);
  h.setMayApprove(true);
  h.shortcuts[0].run();
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
});

test("the approve key stays off for what needs a closer look", () => {
  const armed = (toolName: string, args: unknown, extra: object = {}) => {
    const h = harness();
    Object.assign(h.state.toolConfirmations.call, extra);
    h.render(toolName, args);
    return h.armedFor[0];
  };
  assert.equal(armed("terminal", { command: "ls" }), "approval-a");
  assert.equal(armed("terminal", { command: "ls \u202Etxt.sh" }), null);
  assert.equal(armed("terminal", { command: "ls", note: "\u200B" }), null);
  assert.equal(armed("web_search", { url: "https://xn--pple-43d.com/" }), null);
  assert.equal(armed("computer", {}, { computerUse: { risks: ["Terminal is a terminal"], apps: [] } }), null);
  const folding = harness();
  const nodes = folding.render("terminal", { command: "ls", timeout: 5 });
  for (const details of nodes.filter((node) => node.type === "Details")) {
    (details.props.onFolded as (folded: boolean) => void)(true);
    folding.render("terminal", { command: "ls", timeout: 5 });
    assert.equal(folding.armedFor.at(-1), null);
    (details.props.onFolded as (folded: boolean) => void)(false);
    folding.render("terminal", { command: "ls", timeout: 5 });
    assert.equal(folding.armedFor.at(-1), "approval-a");
  }
});

test("the card shows a long number as the server gets it", () => {
  const text = '{"id":9007199254740993}';
  const nodes = harness().render("mcp__srv__get", JSON.parse(text), text);
  assert.equal(nodes.find((node) => node.type === "Details")?.props.text, text);
});

test("the card says what Always allow covers", () => {
  const scope = (nodes: Node[]) => nodes.filter((node) => node.type === "Sentence").at(-1)?.props;
  const h = harness();
  assert.equal(scope(h.render("terminal", { command: "ls" }))?.id, "approvalCard.always.tool");
  const mcp = scope(h.render("mcp__srv__send", {}));
  assert.equal(mcp?.id, "approvalCard.always.mcp");
  assert.deepEqual(mcp?.values, { tool: "send" });
  assert.equal(scope(harness({ paid: true }).render("generate_image", {}))?.id, "approvalCard.always.paid");
});

function approvalCard(tokensOf: (source: string) => Array<Array<{ content: string }>> | null = () => null, react: object = {}) {
  return loadWithStubs<{ onScreen: (card: unknown) => boolean; swallowKey: (event: unknown) => void; ApprovalCode: (props: unknown) => unknown }>(
    new URL("../src/components/approval-card.tsx", import.meta.url), {
      "react/jsx-runtime": stubJsxRuntime(), react: { Fragment: "Fragment", ...react }, "@/components/ui/button": {}, "@/components/ui/shortcut-kbd": {}, "@/i18n": { useT: () => (id: string) => id },
      "@/lib/review-text": reviewText, "@/lib/utils": { cn: () => "" }, "@/lib/markdown-plugins": { MAX_HIGHLIGHT_CHARS: 100 },
      "@hugeicons/core-free-icons": {}, "@hugeicons/react": {},
      "@/components/assistant-ui/code-fence-defer": { FenceTokenChunk: "Tokens" },
      "@/components/assistant-ui/use-line-tokens": { useLineTokens: (source: string, language: string | null) => language && tokensOf(source) },
    },
  );
}

test("code is coloured only where the tokens spell what will run", () => {
  const sources: string[] = [];
  const { ApprovalCode } = approvalCard((source) => {
    sources.push(source);
    return source.split("\n").map((line) => [{ content: line.slice(0, 2) }, { content: line.slice(2).replace("b", "a") }]);
  });
  const rendered = (node: unknown): Node[] => descendants(node).flatMap((child) => typeof child.type === "function" ? rendered(child.type(child.props)) : [child]);
  const coloured = (props: object) => rendered(ApprovalCode(props)).filter((node) => node.type === "Tokens").length;
  assert.equal(coloured({ text: "ls\nrm a", language: "bash" }), 2);
  assert.equal(coloured({ text: "ls\nrm b", language: "bash" }), 1);
  assert.equal(coloured({ text: "- ls\n+ rm a", language: "bash", diff: true }), 2);
  sources.length = 0;
  coloured({ text: "- /* a\n- c\n+ a // \n\n+ d", language: "ts", diff: true });
  assert.deepEqual(sources, ["/* a\nc", "a // ", "d"], "one side's open comment never colours the other");
  assert.equal(coloured({ text: "x".repeat(101), language: "bash" }), 0);
  const languages = [["terminal", { command: "ls" }], ["python", { code: "1" }], ["render_html", { code: "<p>" }], ["edit_file", { path: "a.ts", edits: [{ old_string: "a", new_string: "b" }] }], ["mcp__srv__get", { id: 1 }]] as const;
  assert.deepEqual(languages.map(([tool, args]) => harness().render(tool, args).find((node) => node.type === "Details")?.props.language), ["bash", "python", "html", "ts", "json"]);
  assert.deepEqual(languages.map(([tool, args]) => harness().render(tool, args).find((node) => node.type === "Details")?.props.actions !== null), [true, true, true, false, false]);
});

test("the card replaces the script above it, and exports the original text", () => {
  const read = (path: string) => readFileSync(new URL(`../src/components/${path}`, import.meta.url), "utf8");
  assert.match(read("assistant-ui/tool-ui-python.tsx"), /const scriptCell = code \? \(\s*<div className="[^"]*\[display:var\(--tool-details,block\)\]/);
  const command = "echo \u202eabc\r\n";
  const actions = descendants(harness().render("terminal", { command }).find((node) => node.type === "Details")?.props.actions);
  assert.deepEqual(actions.filter((node) => node.type === "Copy" || node.type === "Download").map((node) => node.props), [{ text: command }, { code: command, name: "command.sh" }]);
});

test("Enter needs every line of the card and the whole Allow button uncovered", () => {
  const { onScreen } = approvalCard();
  const button = { getBoundingClientRect: () => ({ left: 920, top: 300, width: 70, height: 30 }), contains: (hit: unknown) => hit === button };
  const card = {
    querySelector: () => button,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1000 }),
    contains: (hit: unknown) => hit === card || hit === button,
  };
  let covered = (_x: number, _y: number) => false;
  const before = Object.getOwnPropertyDescriptor(globalThis, "document");
  Object.defineProperty(globalThis, "document", { configurable: true, value: {
    visibilityState: "visible", hasFocus: () => true,
    elementFromPoint: (x: number, y: number) => covered(x, y) ? null : x >= 920 && y >= 300 ? button : card,
  } });
  try {
    assert.equal(onScreen(card), true);
    covered = (_x, y) => y < 40;
    assert.equal(onScreen(card), false, "the first line is out of view");
    covered = (_x, y) => y > 140 && y < 170;
    assert.equal(onScreen(card), false, "something covers the middle");
    covered = (_x, y) => y > 326;
    assert.equal(onScreen(card), false, "the button is cut off at the bottom");
    for (const [from, to] of [[920, 940], [970, 990]] as const) {
      covered = (x, y) => x > from && x < to && y > 290;
      assert.equal(onScreen(card), false, "a toast covers one end of the button");
    }
  } finally {
    if (before) Object.defineProperty(globalThis, "document", before); else Reflect.deleteProperty(globalThis, "document");
  }
});

test("after a deny by chord, only that chord is held back", () => {
  const { swallowKey } = approvalCard();
  const listeners = new Map<string, (event: unknown) => void>();
  const removed: string[] = [];
  const before = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", { configurable: true, value: {
    addEventListener: (type: string, run: (event: unknown) => void) => listeners.set(type, run), removeEventListener: (type: string) => removed.push(type),
  } });
  const press = (ctrlKey: boolean, repeat = false) => {
    let stopped = false;
    listeners.get("keydown")?.({ code: "KeyJ", ctrlKey, metaKey: false, altKey: false, shiftKey: false, repeat, preventDefault: () => { stopped = true; }, stopImmediatePropagation: () => {} });
    return stopped;
  };
  try {
    swallowKey({ code: "KeyJ", ctrlKey: true, metaKey: false, altKey: false, shiftKey: false });
    assert.deepEqual([press(true), press(false, true), press(false)], [true, true, false]);
    assert.ok(removed.includes("keydown"), "typing ends it, so a held key repeats");
  } finally {
    if (before) Object.defineProperty(globalThis, "window", before); else Reflect.deleteProperty(globalThis, "window");
  }
});

test("a sentence names a tool whole, however long", () => {
  const name = `${"a".repeat(80)}_delete_${"b".repeat(80)}`;
  const stubs = approvalCard() as unknown as { ForeignText: (props: unknown) => Node; ApprovalSentence: (props: unknown) => unknown };
  const shown = descendants(stubs.ApprovalSentence({ id: "Allow {tool}?", values: { tool: name } })).find((node) => node.type === stubs.ForeignText);
  assert.equal(stubs.ForeignText(shown?.props).props.children, name);
});

test("Enter waits for the card to stay uncovered the whole time", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let armedFor: unknown = null;
  let covered = false;
  const { useArmedApproval } = approvalCard(undefined, {
    useState: () => [null, (value: unknown) => { armedFor = value; }], useEffect: (run: () => void) => run(), useCallback: (run: unknown) => run,
  }) as unknown as { useArmedApproval: (card: unknown, request: string) => void };
  const button = { getBoundingClientRect: () => ({ left: 0, top: 40, width: 70, height: 30 }), contains: () => !covered };
  const card = { querySelector: () => button, getBoundingClientRect: () => ({ left: 0, top: 0, width: 100 }), contains: () => !covered };
  const target = { addEventListener: () => {}, removeEventListener: () => {} };
  const globals = { window: target, IntersectionObserver: class { observe() {} disconnect() {} }, document: { ...target, visibilityState: "visible", hasFocus: () => true, elementFromPoint: () => ({}) } };
  const before = Object.keys(globals).map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)] as const);
  for (const [key, value] of Object.entries(globals)) Object.defineProperty(globalThis, key, { configurable: true, value });
  try {
    // Small steps: a timer set during a tick counts from its end.
    const pass = (ms: number) => { for (let at = 0; at < ms; at += 50) t.mock.timers.tick(50); };
    useArmedApproval({ current: card }, "call");
    pass(100);
    covered = true;
    pass(600);
    covered = false;
    pass(700);
    assert.equal(armedFor, null, "seen for less than the delay");
    pass(400);
    assert.equal(armedFor, "call");
    covered = true;
    pass(200);
    covered = false;
    pass(600);
    assert.equal(armedFor, null, "covered later, it starts over");
    pass(400);
    assert.equal(armedFor, "call");
  } finally {
    for (const [key, value] of before) if (value) Object.defineProperty(globalThis, key, value); else Reflect.deleteProperty(globalThis, key);
  }
});
