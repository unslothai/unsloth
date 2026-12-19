// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";
import { hasChatFullAccess, withChatFullAccess, type ChatFullAccessGrant } from "../src/features/chat/utils/chat-full-access.ts";
import { alwaysAllowableApp } from "../src/features/computer-use/summary.ts";
import { formatBytes } from "../src/features/hub/lib/format.ts";

type Node = StubElement;
function descendants(node: unknown): Node[] {
  if (Array.isArray(node)) return node.flatMap(descendants);
  if (!node || typeof node !== "object" || !("props" in node)) return [];
  const element = node as Node;
  return [element, ...descendants(element.props.children)];
}

function harness({ owner = true, disclosure = false, grantedThread = "", scopedFull = false, approvalFor = "", alwaysAllowed = [] as string[] } = {}) {
  const requests: unknown[][] = [], grants: ChatFullAccessGrant[] = [], alwaysApps: string[] = [];
  const trustedPaths: string[] = [];
  let trustRefusal = "";
  const values: unknown[] = [];
  let index = 0, epoch = 0;
  let effects: Array<() => void> = [];
  let answer: () => Promise<boolean> = async () => true;
  const confirmation = {
    approvalId: "approval-a", sessionId: "project-shared", threadId: "chat-a",
    runId: "run-a", autoAllowKey: "project-shared:chat-a", toolName: approvalFor as string | undefined,
    ...(disclosure ? { imageDisclosure: { size_bytes: 1, server: "remote", tool: "view", destination: "outside" } } : {}),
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
    alwaysAllowToolsBySession: new Map([["project-shared:chat-a", new Set(alwaysAllowed)]]),
    allowToolAlways: () => {},
    grantChatFullAccess: (grant: ChatFullAccessGrant) => { grants.push(grant); },
    clearToolConfirmation: (id: string) => { delete state.toolConfirmations[id]; },
  };
  const store = Object.assign((selector: (s: typeof state) => unknown) => selector(state), { getState: () => state });
  const module = loadWithStubs<{ ToolConfirmationControls: (props: unknown) => Node }>(
    new URL("../src/components/assistant-ui/tool-confirmation-controls.tsx", import.meta.url), {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useCallback: (fn: unknown) => fn,
        useEffect: (effect: () => void) => { effects.push(effect); },
        useState: (initial: unknown) => {
          const slot = index++;
          if (!(slot in values)) values[slot] = initial;
          return [values[slot], (next: unknown) => { values[slot] = next; }];
        },
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/ui/dropdown-menu": {
        DropdownMenu: "Menu", DropdownMenuContent: "MenuContent", DropdownMenuItem: "MenuItem", DropdownMenuTrigger: "MenuTrigger",
      },
      "@hugeicons/core-free-icons": { ArrowDown01Icon: "chevron" },
      "@hugeicons/react": { HugeiconsIcon: "Icon" },
      "@/components/ui/alert-dialog": { AlertDialog: "Dialog" },
      "@/features/auth": { getAuthSessionEpoch: () => epoch },
      "@/features/auth/account-session": {
        useFullAccessAllowed: () => owner,
        useIsAccountOwner: () => owner,
      },
      "@/features/settings/api/trusted-tool-folders": {
        addTrustedToolFoldersFor: async (paths: string[]) => {
          if (trustRefusal) throw new Error(trustRefusal);
          trustedPaths.push(...paths);
          return paths;
        },
      },
      "@/lib/toast": { toast: { success: () => undefined } },
      "@/features/hub": { formatBytes },
      "@/features/chat/permission-mode-select": { FullAccessConfirmContent: "FullAccessWarning" },
      "@/features/chat/utils/chat-full-access": { hasChatFullAccess, withChatFullAccess },
      "@/features/chat/api/chat-api": {
        resolveToolConfirmation: async (...args: unknown[]) => { requests.push(args); return answer(); },
        ToolApprovalGoneError: class Gone extends Error {},
      },
      "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: store },
      "@/features/computer-use/summary": { COMPUTER_USE_TOOL: "computer", alwaysAllowableApp },
      "@/features/computer-use/store": {
        alwaysAllowComputerUseApp: async (app: string) => { alwaysApps.push(app); },
      },
      "@/i18n": {
        useT: () => (key: string, values?: Record<string, string>) =>
          values ? `${key} ${Object.values(values).join(",")}` : key,
      },
      "@/features/settings": {
        COMPOSER_INPUT_SELECTOR: "textarea", isSurfaceBackgrounded: () => false, useShortcut: () => {},
      },
      "@/features/chat": {
        useChatActive: () => true,
        useChatNavigationStore: (selector: (s: unknown) => unknown) => selector({ selectionActive: false }),
      },
    },
  );
  const render = (toolName = "terminal") => {
    // By default the approval is for the tool the card is drawn for.
    if (!approvalFor) confirmation.toolName = toolName;
    index = 0;
    effects = [];
    const tree = module.ToolConfirmationControls({ toolCallId: "call", toolName, result: undefined, status: { type: "running" } });
    return descendants(tree);
  };
  const get = (nodes: Node[], type: string, label?: string) => {
    const element = nodes.find((node) => node.type === type && (label === undefined || node.props.children === label));
    assert.ok(element, `missing ${label ?? type}`);
    return element;
  };
  return {
    render, get, requests, grants, state, alwaysApps, trustedPaths,
    refuseTrust: (message: string) => { trustRefusal = message; },
    setAnswer: (next: () => Promise<boolean>) => { answer = next; },
    changeAccount: () => { epoch += 1; },
    runEffects: () => { for (const effect of effects) effect(); },
  };
}

async function settle() { await new Promise((resolve) => setTimeout(resolve, 0)); }
function click(node: Node, prop = "onClick") { (node.props[prop] as () => void)(); }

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
    assert.ok(!nodes.some((node) => node.type === "MenuItem" && node.props.children === "Full Access"));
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
  // A session that always allowed the tool by name still asks: the server decides when it stops.
  h.state.alwaysAllowToolsBySession.set("project-shared:chat-a", new Set(["computer"]));
  const nodes = h.render("computer");
  h.runEffects();
  await settle();
  assert.deepEqual(h.requests, []);
  assert.ok(h.get(nodes, "Button", "Allow"));
  assert.ok(h.get(nodes, "Button", "Deny"));
  assert.equal(nodes.some((node) => node.type === "MenuItem" && node.props.children === "Always allow"), false);
  assert.ok(nodes.some((node) => node.type === "p" && node.props.children === "computerUse.approval.note"));
  assert.ok(h.get(harness().render(), "MenuItem", "Always allow"));
});

test("an app new to the chat can be always allowed from its card, a risky call cannot", async () => {
  const h = harness();
  h.state.permissionMode = "auto";
  Object.assign(h.state.toolConfirmations.call, { computerUse: { risks: [], apps: ["Safari"] } });
  const nodes = h.render("computer");
  assert.ok(nodes.some((node) => node.type === "p" && String(node.props.children).includes("computerUse.approval.because")));
  click(h.get(nodes, "MenuItem", "computerUse.approval.alwaysAllowApp Safari"));
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
  assert.deepEqual(h.alwaysApps, ["Safari"]);

  const risky = harness();
  risky.state.permissionMode = "auto";
  Object.assign(risky.state.toolConfirmations.call, { computerUse: { risks: ["Terminal is a terminal"], apps: [] } });
  const riskyNodes = risky.render("computer");
  assert.equal(riskyNodes.filter((node) => node.type === "Button" || node.type === "MenuItem").map((node) => node.props["aria-label"] ?? node.props.children).join("|"), "Allow|More ways to allow|Full Access|Deny");

  // Ask mode asks every call anyway, so an Always allow there would promise what it can't keep.
  const asking = harness();
  Object.assign(asking.state.toolConfirmations.call, { computerUse: { risks: [], apps: ["Safari"] } });
  assert.equal(asking.render("computer").some((node) => String(node.props.children).startsWith("computerUse.approval.alwaysAllowApp")), false);
  click(asking.get(asking.render("computer"), "Button", "Allow"));
  await settle();
  assert.deepEqual(asking.alwaysApps, []);
});

test("an approval parked on a card still drawn for another tool is neither answered nor offered", async () => {
  // tool_start stores the approval before the reused card redraws: the card (terminal here) is not the approval's tool.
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
  assert.ok(h.get(nodes, "span", "Could not send your decision. Try again."));
  click(h.get(nodes, "Button", "Allow"));
  await settle();
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
});

test("a read-only sandbox grant can always allow its folder, then the call runs", async () => {
  const h = harness();
  Object.assign(h.state.toolConfirmations.call, { sandboxPaths: { read: ["/srv/notes/a.txt"], write: [] } });
  click(h.get(h.render(), "MenuItem", "toolApproval.alwaysAllowFolder"));
  // Saving the folder already holds the card: no Deny can slip in before the Allow.
  assert.equal(h.get(h.render(), "Button", "Deny").props.disabled, true);
  await settle();
  assert.deepEqual(h.trustedPaths, ["/srv/notes/a.txt"]);
  assert.deepEqual(h.requests, [["project-shared", "approval-a", "allow", false]]);
});

test("a refused folder keeps the card asking, and writes or other accounts never offer it", async () => {
  const refused = harness();
  refused.refuseTrust("That folder holds a credential.");
  Object.assign(refused.state.toolConfirmations.call, { sandboxPaths: { read: ["/srv/keys/a.txt"], write: [] } });
  click(refused.get(refused.render(), "MenuItem", "toolApproval.alwaysAllowFolder"));
  await settle();
  assert.deepEqual(refused.requests, []);
  assert.ok(refused.render().some((node) => node.props["data-slot"] === "folder-not-trusted"));
  assert.equal(refused.get(refused.render(), "Button", "Deny").props.disabled, false);

  const offered = (h: ReturnType<typeof harness>) =>
    h.render().some((node) => String(node.props.children).startsWith("toolApproval.alwaysAllowFolder"));
  const writing = harness();
  Object.assign(writing.state.toolConfirmations.call, { sandboxPaths: { read: ["/srv/a"], write: ["/srv/out"] } });
  assert.equal(offered(writing), false);
  const managed = harness({ owner: false });
  Object.assign(managed.state.toolConfirmations.call, { sandboxPaths: { read: ["/srv/a"], write: [] } });
  assert.equal(offered(managed), false);
});
