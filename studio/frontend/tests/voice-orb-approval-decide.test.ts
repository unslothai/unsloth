// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as orbWidget from "../src/features/chat/voice/orb-widget.ts";
import * as orbWidgetReturn from "../src/features/chat/voice/orb-widget-return.ts";
import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

type Entry = {
  approvalId: string;
  sessionId: string;
  autoAllowKey: string;
  imageDisclosure?: unknown;
};
type Call = { toolName: string; args: unknown };
const search: Call = { toolName: "web_search", args: { query: "weather" } };

const toolArgText = loadWithStubs<object>(
  new URL("../src/components/assistant-ui/tool-arg-text.ts", import.meta.url),
  {},
);
const brief = (described: Call | null) =>
  loadWithStubs<{
    toolBrief: (id: string) => string;
    toolLabel: (id: string) => string;
    approvalNeedsCard: (id: string, ask: object) => boolean;
  }>(
    new URL("../src/features/chat/voice/approval-brief.ts", import.meta.url),
    {
      "@/components/assistant-ui/tool-arg-text": toolArgText,
      "./voice-loop-bridge": { describeToolCall: () => described },
    },
  );

type Result = "ok" | "retry" | "gone" | "missing" | "needs_card";
type Decide = (id: string, decision: "allow" | "deny") => Promise<Result>;

class GoneError extends Error {}

function fakeStore(
  confirmations: Record<string, Entry>,
  extra: Record<string, unknown> = {},
) {
  const log: string[] = [];
  const state: Record<string, unknown> = {
    toolConfirmations: { ...confirmations },
    allowToolAlways: (key: string, name: string) =>
      log.push(`always ${key} ${name}`),
    clearToolConfirmation: (id: string) => {
      log.push(`clear ${id}`);
      const next = { ...(state.toolConfirmations as Record<string, Entry>) };
      delete next[id];
      state.toolConfirmations = next;
    },
    ...extra,
  };
  const store = Object.assign(
    <T>(select: (s: typeof state) => T) => select(state),
    {
      getState: () => state,
      subscribe: () => () => undefined,
    },
  );
  return { store, state, log };
}

function loadDecide(
  confirmations: Record<string, Entry>,
  resolve: () => Promise<boolean>,
  described: Call = search,
) {
  const { store, log } = fakeStore(confirmations);
  const mod = loadWithStubs<{ decideToolCall: Decide }>(
    new URL("../src/features/chat/tool-decision.ts", import.meta.url),
    {
      "./api/chat-api": {
        ToolApprovalGoneError: GoneError,
        resolveToolConfirmation: async (
          sessionId: string,
          approvalId: string,
          decision: string,
        ) => {
          log.push(`post ${sessionId} ${approvalId} ${decision}`);
          return resolve();
        },
      },
      "./stores/chat-runtime-store": { useChatRuntimeStore: store },
      "./voice/approval-brief": brief(described),
    },
  );
  return { decide: mod.decideToolCall, log };
}

const call = { approvalId: "ap1", sessionId: "sess", autoAllowKey: "sess:A" };

test("Allow or Deny posts the decision, then clears the call, and never grants Always allow", async () => {
  for (const decision of ["allow", "deny"] as const) {
    const { decide, log } = loadDecide({ c1: call }, async () => true);
    assert.equal(await decide("c1", decision), "ok");
    assert.deepEqual(log, [`post sess ap1 ${decision}`, "clear c1"]);
  }
});

test("an image share is never allowed from the orb: it needs the chat card's disclosure", async () => {
  const shared = {
    ...call,
    imageDisclosure: { server: "mcp" },
  } as unknown as Entry;
  const { decide, log } = loadDecide({ c1: shared }, async () => true);
  assert.equal(await decide("c1", "allow"), "needs_card");
  assert.deepEqual(log, []);
  assert.equal(await decide("c1", "deny"), "ok");
});

test("Allow from the orb needs the chat card unless the brief shows the whole call", async () => {
  const long = `echo ok${" ".repeat(60)}; rm -rf ~/work`;
  const cases: [Call, object][] = [
    [{ toolName: "terminal", args: { command: long } }, {}],
    [{ toolName: "terminal", args: { command: "ls" } }, {}],
    [{ toolName: "edit_file", args: { path: "a.py", new_text: "x" } }, {}],
    [{ toolName: "web_search", args: { query: "q".repeat(61) } }, {}],
    [{ toolName: "web_search", args: { query: "a", url: "http://b.c" } }, {}],
    [search, { toolName: "terminal" }],
    [search, { sandboxPaths: { read: ["/home"], write: [] } }],
    [search, { mcpConnection: "m" }],
  ];
  for (const [described, extra] of cases) {
    const { decide, log } = loadDecide(
      { c1: { ...call, ...extra } },
      async () => true,
      described,
    );
    assert.equal(await decide("c1", "allow"), "needs_card");
    assert.deepEqual(log, []);
    assert.equal(await decide("c1", "deny"), "ok");
  }
  const { decide } = loadDecide({ c1: call }, async () => true, {
    toolName: "search_knowledge_base",
    args: { query: "refund policy", top_k: 5 },
  });
  assert.equal(await decide("c1", "allow"), "ok");
});

test("a post that fails leaves the call answerable and grants nothing", async () => {
  for (const resolve of [
    async () => false,
    async () => Promise.reject(new Error("network")),
  ]) {
    const { decide, log } = loadDecide({ c1: call }, resolve);
    assert.equal(await decide("c1", "allow"), "retry");
    assert.deepEqual(log, ["post sess ap1 allow"]);
  }
});

test("an approval the backend no longer holds is gone, not retryable", async () => {
  const { decide, log } = loadDecide({ c1: call }, async () =>
    Promise.reject(new GoneError()),
  );
  assert.equal(await decide("c1", "allow"), "gone");
  assert.deepEqual(log, ["post sess ap1 allow"]);
});

test("a call already answered elsewhere is missing and posts nothing", async () => {
  const { decide, log } = loadDecide({}, async () => true);
  assert.equal(await decide("c1", "allow"), "missing");
  assert.deepEqual(log, []);
});

function renderCard(opts: { name: string | null; disclosure?: boolean }) {
  const calls: unknown[][] = [];
  const { store } = fakeStore({
    c1: {
      ...call,
      ...(opts.disclosure ? { imageDisclosure: { count: 1 } } : {}),
    },
  });
  const Button = (props: Record<string, unknown>) => props;
  const mod = loadWithStubs<{
    OrbApprovalCard: (p: { id: string; more: number }) => StubElement;
  }>(
    new URL(
      "../src/components/assistant-ui/orb-approval-card.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: { useState: (v: unknown) => [v, () => undefined] },
      "@/components/ui/button": { Button },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: store,
      },
      "@/features/chat/tool-decision": {
        decideToolCall: (...args: unknown[]) => {
          calls.push(args);
          return Promise.resolve("ok");
        },
      },
      "@/features/chat/voice/approval-brief": brief(
        opts.name === null ? null : { ...search, toolName: opts.name },
      ),
      "@/features/chat/voice/orb-widget": orbWidget,
      "@/features/chat/voice/voice-loop-bridge": {
        describeToolCall: () =>
          opts.name === null ? null : { toolName: opts.name, args: {} },
      },
      "@/i18n": { useT: () => (key: string) => key },
    },
  );
  const tree = mod.OrbApprovalCard({ id: "c1", more: 0 });
  const buttons: StubElement[] = [];
  const walk = (node: unknown) => {
    if (Array.isArray(node)) return node.forEach(walk);
    if (!node || typeof node !== "object") return;
    const el = node as StubElement;
    if (el.type === Button) buttons.push(el);
    walk(el.props?.children);
  };
  walk(tree);
  const press = (label: string) => {
    const b = buttons.find((x) => x.props.children === label);
    assert.ok(b, `no ${label} button`);
    (b.props.onClick as () => void)();
  };
  return { labels: buttons.map((b) => b.props.children), press, calls };
}

test("the orb card's buttons make the chat card's decision, with no Always allow", () => {
  const card = renderCard({ name: "web_search" });
  assert.deepEqual(card.labels, ["browser.agent.allow", "browser.agent.deny"]);
  card.press("browser.agent.allow");
  card.press("browser.agent.deny");
  assert.deepEqual(card.calls, [
    ["c1", "allow"],
    ["c1", "deny"],
  ]);
});

test("the orb card sends a command to the chat card instead of offering Allow", () => {
  assert.deepEqual(renderCard({ name: "terminal" }).labels, [
    "voiceControls.backToChat",
    "browser.agent.deny",
  ]);
});

const g = globalThis as { document?: unknown };
if (!("document" in g)) {
  g.document = {
    documentElement: {
      classList: { contains: (c: string) => c === "dark" },
      getAttribute: (n: string) => (n === "data-palette" ? "matcha" : null),
    },
  };
  test.after(() => Reflect.deleteProperty(g, "document"));
}

async function loadHost(
  confirmations: Record<string, Entry>,
  inVoiceThread: string[],
  needsCard = false,
) {
  const listeners = new Map<string, (e: { payload: unknown }) => void>();
  const emitted: { event: string; payload: unknown }[] = [];
  const decided: unknown[][] = [];
  const { store, state } = fakeStore(confirmations, {
    voiceOrbState: "thinking",
    voicePaused: false,
    voiceMuted: false,
    setVoiceMuted: (muted: boolean) => {
      state.voiceMuted = muted;
    },
    voiceMode: "active",
    activeThreadId: "A",
  });
  const onces = new Map<string, () => void>();
  const widget = {
    once: async (event: string, fn: () => void) => {
      onces.set(event, fn);
      return () => undefined;
    },
  };
  const tauri = {
    "@tauri-apps/api/webviewWindow": {
      WebviewWindow: { getByLabel: async () => widget },
    },
    "@tauri-apps/api/window": {
      getCurrentWindow: () => ({ onFocusChanged: async () => () => undefined }),
    },
    "@tauri-apps/api/event": {
      emitTo: async (_target: string, event: string, payload: unknown) => {
        emitted.push({ event, payload });
      },
      listen: async (event: string, fn: (e: { payload: unknown }) => void) => {
        listeners.set(event, fn);
        return () => undefined;
      },
    },
    "@tauri-apps/api/core": { invoke: async () => undefined },
  };
  const host = loadWithStubs<{ prewarmOrbWidget: () => Promise<boolean> }>(
    new URL("../src/features/chat/voice/orb-widget-host.ts", import.meta.url),
    {
      ...tauri,
      "@/features/chat/adapters/studio-voice-loop-adapter": {
        reacquireMic: () => undefined,
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: store,
      },
      "@/features/chat/tool-decision": {
        decideToolCall: (...args: unknown[]) => {
          decided.push(args);
          return Promise.resolve("ok");
        },
      },
      "@/i18n": { translate: (key: string) => `t:${key}` },
      "./approval-brief": {
        approvalNeedsCard: () => needsCard,
        toolBrief: (id: string) => `brief ${id}`,
        toolLabel: (id: string) => id,
      },
      "./orb-config": { SPECTRUM_SIDE: {} },
      "./orb-widget": orbWidget,
      "./orb-widget-return": orbWidgetReturn,
      "./voice-loop-bridge": {
        describeToolCall: (id: string) =>
          inVoiceThread.includes(id) ? { toolName: "x", args: {} } : null,
        requestVoicePauseToggle: () => undefined,
        requestVoiceStopSpeaking: () => undefined,
      },
      "./voice-spectrum": {
        SPECTRUM_BANDS: 4,
        onSpectrumFrame: () => () => undefined,
        readSpectrum: () => 0,
      },
      "./voice-trace": { voiceTrace: () => undefined },
    },
  );
  assert.equal(await host.prewarmOrbWidget(), true);
  const last = () =>
    emitted.filter((e) => e.event === orbWidget.ORB_WIDGET_STATE_EVENT).at(-1)
      ?.payload as orbWidget.OrbWidgetSnapshot;
  test.after(() => onces.get("tauri://destroyed")?.());
  return { listeners, last, decided, state };
}

test("the widget's popup shows the voiced chat's call, not another pane's, with translated labels and the theme", async () => {
  const { last } = await loadHost(
    {
      "call-compare-pane-B": { ...call, autoAllowKey: "sess:B" },
      "call-voice-A": call,
    },
    [],
  );
  const snap = last();
  assert.equal(snap.approval?.id, "call-voice-A");
  assert.equal(snap.approval?.more, null);
  assert.deepEqual(snap.labels, {
    pause: "t:voiceOrb.bar.pause",
    resume: "t:voiceOrb.bar.resume",
    stop: "t:voiceOrb.bar.stop",
    back: "t:voiceOrb.bar.back",
    mute: "t:voiceOrb.bar.mute",
    unmute: "t:voiceOrb.bar.unmute",
  });
  assert.deepEqual(snap.theme, { dark: true, palette: "matcha" });
});

test("the popup names the chat card, not Allow, for a call its line cannot show whole", async () => {
  const { last } = await loadHost({ "call-voice-A": call }, [], true);
  assert.equal(last().approval?.allow, "t:voiceControls.backToChat");
});

test("only another pane's call waiting: the widget shows no popup", async () => {
  const { last } = await loadHost(
    { "call-compare-pane-B": { ...call, autoAllowKey: "sess:B" } },
    [],
  );
  assert.equal(last().approval, null);
});

test("Allow and Deny on the popup make the chat card's decision, never an Always allow", async () => {
  const { listeners, decided } = await loadHost({ "call-voice-A": call }, []);
  const fire = listeners.get(orbWidget.ORB_WIDGET_APPROVAL_EVENT);
  assert.ok(fire);
  fire({ payload: { id: "call-voice-A", decision: "allow" } });
  fire({ payload: { id: "call-voice-A", decision: "deny" } });
  fire({ payload: { id: "call-voice-A", decision: "always" } });
  fire({ payload: "allow" });
  assert.deepEqual(decided, [
    ["call-voice-A", "allow"],
    ["call-voice-A", "deny"],
  ]);
});

test("the widget's mic button flips the one muted flag the composer's mic button uses", async () => {
  const { listeners, last, state } = await loadHost({}, []);
  const act = listeners.get(orbWidget.ORB_WIDGET_ACTION_EVENT);
  const ready = listeners.get(orbWidget.ORB_WIDGET_READY_EVENT);
  assert.ok(act && ready);
  act({ payload: "toggle-mute" });
  assert.equal(state.voiceMuted, true);
  ready({ payload: null });
  assert.equal(last().muted, true);
  act({ payload: "toggle-mute" });
  assert.equal(state.voiceMuted, false);
});
