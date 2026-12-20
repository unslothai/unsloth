// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present The Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The interim plain-chat boundary needs a shared visible state, not a silent
// payload edit: both composers show the explanation and disable execution controls.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const { remotePlainChatActive } = loadWithStubs<{
  remotePlainChatActive: (target: unknown) => boolean;
}>(
  new URL("../src/features/chat/remote-plain-chat.ts", import.meta.url),
  {
    react: { useSyncExternalStore: () => false },
    "@/lib/api-base": {
      getApiTarget: () => ({ kind: "local", port: 8888 }),
      subscribeApiTarget: () => () => undefined,
    },
  },
);

const NOTICE_URL = new URL(
  "../src/features/chat/remote-plain-chat-notice.tsx",
  import.meta.url,
);

type Element = { type: unknown; props: Record<string, unknown> };

function loadNotice() {
  return loadWithStubs<{
    RemotePlainChatNotice: (props: {
      remotePlainChat: boolean;
      onUseLocal?: () => void;
    }) => Element | null;
    REMOTE_PLAIN_CHAT_TITLE: string;
    REMOTE_PLAIN_CHAT_DETAIL: string;
    REMOTE_PLAIN_CHAT_LOCAL_ACTION: string;
  }>(NOTICE_URL, {
    "react/jsx-runtime": stubJsxRuntime(),
    "@/components/ui/button": { Button: "Button" },
    "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
    "@/lib/hugeicons-derived": { ShieldCheckIcon: "ShieldCheckIcon" },
  });
}

function findAll(node: unknown, predicate: (value: unknown) => boolean): unknown[] {
  if (Array.isArray(node)) return node.flatMap((item) => findAll(item, predicate));
  if (!node || typeof node !== "object") return [];
  const element = node as Element;
  const own = "props" in element && predicate(node) ? [node] : [];
  return [...own, ...findAll(element.props?.children, predicate)];
}

test("the shared remote-plain-chat predicate follows only the active target", () => {
  assert.equal(
    remotePlainChatActive({ kind: "local", port: 8888 }),
    false,
  );
  assert.equal(
    remotePlainChatActive({
      kind: "remote",
      profileId: "office",
      baseUrl: "https://studio.example.com",
    }),
    true,
  );
  assert.equal(remotePlainChatActive(null), false);
});

test("the notice explains chat-only mode and offers an explicit local action", () => {
  const notice = loadNotice();
  let local = 0;
  const tree = notice.RemotePlainChatNotice({
    remotePlainChat: true,
    onUseLocal: () => {
      local += 1;
    },
  });
  assert.ok(tree);
  assert.equal(tree.props.role, "note");
  assert.equal(tree.props["data-remote-plain-chat"], "true");

  const buttons = findAll(
    tree,
    (value) => (value as Element).type === "Button",
  ) as Element[];
  assert.equal(buttons.length, 1);
  assert.equal(buttons[0]?.props.children, notice.REMOTE_PLAIN_CHAT_LOCAL_ACTION);
  (buttons[0]?.props.onClick as () => void)();
  assert.equal(local, 1);

  const texts = findAll(tree, () => true)
    .map((value) => (value as Element).props?.children)
    .filter((value): value is string => typeof value === "string");
  assert.ok(texts.includes(notice.REMOTE_PLAIN_CHAT_TITLE));
  assert.ok(texts.includes(notice.REMOTE_PLAIN_CHAT_DETAIL));
  assert.equal(notice.RemotePlainChatNotice({ remotePlainChat: false }), null);
});

test("both composers render the notice and disable every execution toggle in remote mode", () => {
  for (const path of [
    "src/components/assistant-ui/thread.tsx",
    "src/features/chat/shared-composer.tsx",
  ]) {
    const source = readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
    assert.match(source, /useRemotePlainChat\(\)/, `${path}: no shared state`);
    assert.match(
      source,
      /RemotePlainChatNotice/,
      `${path}: no visible plain-chat explanation`,
    );
    assert.match(
      source,
      /requestLocalConnection/,
      `${path}: no explicit local action`,
    );
  }

  const thread = readFileSync(
    new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
    "utf8",
  );
  assert.match(thread, /disabled=\{remotePlainChat\}/);
  assert.match(thread, /data-remote-plain-chat=/);
  assert.match(
    thread,
    /remotePlainChat \|\| \(modelLoaded && !\(supportsTools \|\| supportsBuiltinWebSearch\)\);/,
  );
  assert.match(thread, /const mcpDisabled = remotePlainChat \|\|/);
  for (const path of [
    "src/features/browser/agent/lazy-composer-toggle.tsx",
    "src/features/computer-use/lazy-composer-toggle.tsx",
  ]) {
    const toggle = readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
    assert.match(toggle, /useRemotePlainChat\(\)/, `${path}: no shared state`);
    assert.match(
      toggle,
      /if \(remotePlainChat\) return null;/,
      `${path}: remote menu item still renders`,
    );
  }

  const shared = readFileSync(
    new URL("../src/features/chat/shared-composer.tsx", import.meta.url),
    "utf8",
  );
  assert.match(shared, /const searchDisabled =\s*remotePlainChat \|\|/);
  assert.match(shared, /const codeDisabled =\s*remotePlainChat \|\|/);
  assert.match(shared, /const webFetchDisabled =\s*remotePlainChat \|\|/);
  assert.match(shared, /const ragDisabled =\s*remotePlainChat \|\|/);
  assert.match(shared, /\{!remotePlainChat && mcpEnabledForChat \?/);
  assert.match(shared, /\{!remotePlainChat \? <SkillsComposerButton/);
  assert.match(shared, /disabled=\{!supportsTools \|\| remotePlainChat\}/);
  assert.match(shared, /disabled=\{remotePlainChat\}/);

  // Upstream folded hosted and resident image generation into Create image, so the
  // shared component and the turn setup carry the gate the old Images toggle had.
  const createImage = readFileSync(
    new URL("../src/features/chat/create-image-toggle.tsx", import.meta.url),
    "utf8",
  );
  assert.match(createImage, /useRemotePlainChat\(\)/);
  assert.match(createImage, /return remotePlainChat \|\| modelCannotCreateImage;/);
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  assert.match(adapter, /let createImageEnabled =\s*!remotePlainChat &&/);
  assert.match(adapter, /const imageGenerationEnabledForThisTurn =\s*!remotePlainChat &&/);
  assert.match(
    adapter,
    /researchSettings && durablePayload\.deep_research_armed/,
  );
  // Setup writes stay bound to the target generation that authorized them:
  // every MCP callback rechecks it, so a profile switch during a read cannot
  // spend a create/enable on the new destination.
  assert.match(adapter, /const createImageTargetGeneration = getApiTargetGeneration\(\);/);
  assert.match(adapter, /list: \(\) => guarded\(\(\) => listMcpServers\(\)\),/);
  assert.match(adapter, /create: \(payload\) => guarded\(\(\) => createMcpServer\(payload\)\),/);
  assert.match(adapter, /enable: \(id\) => guarded\(/);
  // A stale image-edit reference must not block a remote text turn.
  assert.match(
    adapter,
    /if \(remotePlainChat && selectedImageEditReference\) \{[\s\S]*?selectedImageEditReference = null;/,
  );
  // The character transform runs before the policy, never behind it.
  assert.ok(
    adapter.indexOf("nudge_tool_calls: false };") <
      adapter.indexOf("The remote plain-chat policy runs last"),
    "character nudge re-added behind the remote policy",
  );

  // Upstream's plus-menu sections sit beside the submenus, so they need the
  // same gate: a connector row creates an enabled MCP server, and a skill row
  // enables the skill, both on whatever target is current.
  assert.match(shared, /const connectorsShown = !remotePlainChat && supportsTools;/);
  for (const composer of [thread, shared]) {
    assert.match(composer, /!remotePlainChat && skillsSwitchOn &&/);
    assert.match(composer, /const addSkillShown = !remotePlainChat &&/);
  }
  const runtime = readFileSync(
    new URL("../src/features/chat/runtime-provider.tsx", import.meta.url),
    "utf8",
  );
  assert.match(runtime, /pendingHandoff = getApiTarget\(\)\.kind !== "remote" &&/);
  assert.match(runtime, /getApiTarget\(\)\.kind !== "remote" &&\s*researchQuestion !== null/);
  const approvals = readFileSync(
    new URL("../src/components/assistant-ui/tool-confirmation-controls.tsx", import.meta.url),
    "utf8",
  );
  assert.match(approvals, /const showControls = awaiting && !decided && !remotePlainChat;/);
  assert.match(adapter, /const codeExecEnabledForThisTurn = Boolean\(\s*!remotePlainChat &&/);
  assert.match(adapter, /Deep research is unavailable while this hub is in plain chat mode/);

  const ragGate = readFileSync(
    new URL(
      "../src/features/chat/hooks/use-rag-tool-disabled.ts",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(ragGate, /useRemotePlainChat\(\)/);
  assert.match(ragGate, /return \(\s*remotePlainChat \|\|/);

  // The compact pill rules must still reach pills wrapped in the remote-mode fieldset.
  const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");
  assert.match(css, /fieldset\s*> button\.composer-pill-btn/);
});
