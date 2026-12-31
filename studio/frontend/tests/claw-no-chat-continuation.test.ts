// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { open, type Props, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const THREAD = readSrc("components/assistant-ui/thread.tsx");
const component = (name: string) => `const ${name}: FC${THREAD.split(`\nconst ${name}: FC`)[1].split("\n};", 1)[0]}\n};`;
const { outputText } = ts.transpileModule(`${component("GoOnButton")}\n${component("ContinueMessageBarForLastMessage")}`, {
  fileName: "thread.tsx",
  compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React, jsxFactory: "h", jsxFragmentFactory: "Fragment" },
});
const h = (type: unknown, props: Props | null, ...children: unknown[]) => ({ type, props: { ...props, children } });

async function lastReply(inAgent: boolean, reason: string, { canResume = true, automatic = false } = {}) {
  const seen = { runs: 0, offers: 0 };
  const run = () => void (seen.runs += 1);
  const messages = [{ id: "question" }, { id: "reply" }];
  const scope: Props = {
    ...react, h,
    useT: () => (key: string) => key,
    useInClawThread: () => inAgent,
    useAui: () => ({ message: () => ({ reload: run }), thread: () => ({ getState: () => ({ messages }) }), threadListItem: () => ({ getState: () => ({ id: "t" }) }) }),
    useAuiState: (select: (state: Props) => unknown) => select({ message: { id: "reply" }, thread: { messages }, threadListItem: { id: "t", remoteId: "t" } }),
    useContinuation: () => ({ messageId: "reply", reason, canResume, resumedChars: 9, startContinuation: run }),
    useChatIsRefused: () => false,
    useChatActive: () => true,
    offerStoppedReply: () => void (seen.offers += 1),
    refreshTokenLimit: async () => {},
    incompleteRemedyKey: () => null,
    incompleteNoticeKey: String,
    shouldAutoContinueMessage: () => automatic,
    claimAutoContinue: async () => "started",
    Button: "Button",
  };
  for (const name of ["holdAutoContinueRun", "recordAutoContinue", "markAutomaticRunStart", "watchAutoContinueRun"]) scope[name] = () => {};
  const known = new Proxy(scope, { has: (_, name) => typeof name === "string" && !(name in globalThis), get: (all, name) => (name in all ? all[name as string] : name) });
  const bar = open(new Function("scope", `with (scope) { ${outputText}; return ContinueMessageBarForLastMessage; }`)(known));
  await bar.settle();
  const buttons = bar.find("Button");
  for (const button of buttons) button.props.onClick();
  const notice = bar.find("span").some(({ props }) => props.children.includes(reason));
  bar.close();
  return { ...seen, buttons: buttons.length, notice };
}

test("a stopped or cut reply says so in the Agent, and nothing there starts a Chat request", async () => {
  const replies = [
    ["cancelled", {}],
    ["length", {}],
    ["length", { automatic: true }],
    ["token_limit", {}],
    ["token_limit", { canResume: false }],
  ] as const;
  for (const [reason, options] of replies) {
    const label = `${reason} ${JSON.stringify(options)}`;
    const chat = await lastReply(false, reason, options);
    assert.ok(chat.runs > 0, `Chat goes on: ${label}`);
    const agent = await lastReply(true, reason, options);
    assert.deepEqual(agent, { runs: 0, offers: 0, buttons: 0, notice: true }, label);
  }
});
