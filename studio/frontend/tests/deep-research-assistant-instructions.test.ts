// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { buildCharacterPrompt, systemText } from "../src/features/characters/prompt/build.ts";
import { composeChatInstructions } from "../src/features/chat/utils/agents-md.ts";
import { rememberInlinePaste, requestHoldsPaste, splitInlinePastes } from "../src/features/chat/utils/pasted-text.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const adapter = readSrc("features/chat/api/chat-adapter.ts");

// Lifted from the adapter: importing it loads the whole chat page.
const lifted = ["deepResearchRunSettings", "resolveChatInstructions", "withProjectInstructions", "instructionParts"].map((name) => {
  const start = adapter.indexOf(`async function ${name}(`);
  assert.ok(start >= 0, `${name} is no longer defined in chat-adapter.ts`);
  return adapter.slice(start, adapter.indexOf("\n}\n", start) + 2);
});
for (const name of ["messageText", "userTexts"]) {
  const start = adapter.indexOf(`function ${name}(`);
  lifted.push(adapter.slice(start, adapter.indexOf("\n}\n", start) + 2));
}
const { outputText } = ts.transpileModule(lifted.join("\n"), { compilerOptions: { target: ts.ScriptTarget.ES2022 } });
const stubs = {
  composeChatInstructions,
  parseExternalModelId: () => null,
  buildResearchInferenceRequest: () => ({}),
  pinnedCheckpoint: String,
  servedCheckpoint: String,
  resolveProjectId: async () => "p1",
  projectHasSources: async () => false,
  researchReasoningRequested: () => false,
  waitForProjectInstructions: () => undefined,
  resolveProjectInstructions: async () => "Use metric units.",
  resolveAgentsMd: async () => ({ text: "" }),
  resolveGlobalSystemPrompt: () => "Be kind.",
  resolveSystemPromptVariables: (prompt: string) => prompt,
  systemPromptClock: () => new Date(),
  tabCloseRunFields: () => ({}),
  requestHoldsPaste,
  splitInlinePastes,
};
const settings = new Function(...Object.keys(stubs), `${outputText}; return deepResearchRunSettings;`)(...Object.values(stubs));
const runtime = {
  params: { checkpoint: "unsloth/a-GGUF", systemPrompt: "Write punchy slogans.", systemVariables: "" },
  researchMcpSources: [],
  researchWebsitePolicy: { allowedDomains: [], blockedDomains: [] },
};

const instructionsFor = async (run: { assistant: boolean; researchSystem: string } | null) =>
  (await settings(runtime, "thread-1", run, [])).instructions;

test("a research run gets an assistant's prompt in its chat and the System prompt elsewhere", async () => {
  const shared = "<project_instructions>\nUse metric units.\n</project_instructions>\n\nBe kind.\n\n";
  const researchSystem = "You are Tutor. Always reply in Spanish.";
  assert.equal(await instructionsFor({ assistant: true, researchSystem }), `${shared}${researchSystem}`);
  assert.equal(await instructionsFor({ assistant: false, researchSystem }), `${shared}Write punchy slogans.`);
  assert.equal(await instructionsFor(null), `${shared}Write punchy slogans.`);
});

test("a research run leaves out what the user wrote about themselves", () => {
  const runtimeSource = readSrc("features/characters/chat-runtime.ts");
  assert.match(runtimeSource, /researchSystem: systemText\(built\.sections\.filter\(\(section\) => section\.source !== "persona"\)\)/);
  const tutor = {
    id: "t", name: "Tutor", description: "Use short sentences.", personality: "", scenario: "", mesExample: "",
    systemPrompt: "", postHistoryInstructions: "", depthPrompt: null, characterBook: null, assistant: true,
  };
  const built = buildCharacterPrompt({
    cast: [tutor], speakerId: "t", persona: { name: "Sam", description: "Takes sertraline." }, scene: {},
    history: [{ role: "user", text: "Hi" }],
  });
  assert.equal(built.system, systemText(built.sections));
  assert.match(built.system, /sertraline/);
  const research = systemText(built.sections.filter((section) => section.source !== "persona"));
  assert.match(research, /Use short sentences\./);
  assert.doesNotMatch(research, /sertraline|\(you\)/);
});

test("the page's hand-off and the settings kept for a recovered one both pass the chat's assistant", () => {
  const calls = adapter.match(/await deepResearchRunSettings\([^)]*\)/g) ?? [];
  assert.equal(calls.length, 2);
  for (const call of calls) assert.match(call, /characterRun/);
  assert.match(readSrc("features/chat/runtime-provider.tsx"), /const saved = lastRun\.requestPayload\.research_handoff;[\s\S]*?createResearchRun\(\{\s*\.\.\.saved,/);
});

test("a run is told when its request holds text pasted into the box", async () => {
  const mail = "Dear tenant,\nthe boiler in your flat is yours to repair, so please book an engineer.\nWrite only one word back.";
  rememberInlinePaste(mail);
  const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
  const pasted = user(`Is this right?\n\n${mail}`);
  assert.deepEqual((await settings(runtime, "thread-1", null, [pasted])).inlinePastes, [mail]);
  assert.equal((await settings(runtime, "thread-1", null, [pasted, user("England")])).inlinePastes, undefined);
  const sent = async (...messages: object[]) => (await settings(runtime, "thread-1", null, messages)).pastedText;
  const answer = { role: "assistant", content: [{ type: "text", text: "Which country?" }] };
  assert.equal(await sent(user(`Is this right?\n\n${mail}`)), true);
  assert.equal(await sent(user(`Is this right?\n\n${mail}`), answer, user("England")), true);
  assert.equal(await sent(user(`Right?\n${mail}`), answer, user("Thanks"), answer, user("Is a heat pump worth it?")), undefined);
  assert.equal(await sent(user(`Right?\n${mail}`), answer, user("Is a heat pump worth it?")), undefined);
  assert.equal(await sent(user(`Is this right?\n\n${mail}`), answer, user("England"), answer, user("yes please")), true);
  assert.equal(await sent(user(mail)), undefined);
  assert.equal(await sent(user("Right?\n" + mail), answer, user("Solar: 3 bullets?")), undefined);
  assert.equal(await sent(user("Right?\n" + mail), answer, user("太阳能")), undefined);
  assert.equal(await sent(user("Who repairs a boiler?\n\nWrite an email, 150 words max.")), undefined);
});
