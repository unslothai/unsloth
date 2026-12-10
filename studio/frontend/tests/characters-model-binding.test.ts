// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseExternalModelId } from "../src/features/chat/external-providers.ts";
import { blankDraft, toSavePayload } from "../src/features/characters/draft.ts";
import { servedByOf } from "../src/features/characters/meta.ts";
import {
  absentIds,
  boundCheckpoint,
  presenceOf,
  UNREACHABLE_MS,
} from "../src/features/characters/model-binding.ts";
import { nextInRound, resolveSpeaker } from "../src/features/characters/prompt/round.ts";
import type { Character, ChatScene, ModelBinding } from "../src/features/characters/types.ts";

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

function member(id: string, name: string, modelBinding: ModelBinding | null = null): Character {
  return {
    id, name, talkativeness: 0.5, description: "", personality: "", scenario: "", firstMes: "", alternateGreetings: [],
    mesExample: "", systemPrompt: "", postHistoryInstructions: "", creatorNotes: "", creator: "", characterVersion: "",
    tags: [], favorite: false, depthPrompt: null, characterBook: null, extensions: {}, hasAvatar: false, avatarType: null,
    avatarRev: 0, createdAt: 0, updatedAt: 0, lastChatAt: null, chatCount: 0, cardSpec: null, modelBinding,
  };
}

const SAGE: ModelBinding = { connectionId: "box-a", modelId: "org/sage-8b" };
const available = () => null;

test("an unbound character speaks through the chat's model, a bound one through its own", () => {
  assert.deepEqual(presenceOf(member("a", "Ann"), available), { kind: "chat-model" });
  assert.equal(boundCheckpoint(member("a", "Ann")), null);
  const sage = presenceOf(member("s", "Sage", SAGE), available);
  assert.equal(sage.kind, "bound");
  // The same id a model picked from that connection has, so the run takes the ordinary connection path.
  assert.deepEqual(parseExternalModelId(boundCheckpoint(member("s", "Sage", SAGE))), {
    providerId: "box-a",
    modelId: "org/sage-8b",
  });
  // Half a binding binds nothing.
  assert.equal(presenceOf(member("h", "Half", { connectionId: "box-a", modelId: "" }), available).kind, "chat-model");
});

test("a bound character whose model is not available is absent, with the reason, and never borrows a model", () => {
  const gone = presenceOf(member("s", "Sage", SAGE), () => "connection-missing");
  assert.equal(gone.kind, "absent");
  assert.equal(gone.kind === "absent" && gone.reason, "connection-missing");
  const checkpoint = boundCheckpoint(member("s", "Sage", SAGE))!;
  const now = 1_000_000;
  const down = presenceOf(member("s", "Sage", SAGE), available, { [checkpoint]: now + UNREACHABLE_MS }, now);
  assert.equal(down.kind === "absent" && down.reason, "unreachable");
  // The mark lapses on its own: they are tried again.
  assert.equal(presenceOf(member("s", "Sage", SAGE), available, { [checkpoint]: now }, now).kind, "bound");
  // A setting that rules the connection out is reported ahead of a passing outage.
  const both = presenceOf(member("s", "Sage", SAGE), () => "missing-api-key", { [checkpoint]: now + 1 }, now);
  assert.equal(both.kind === "absent" && both.reason, "missing-api-key");
});

const scene: ChatScene = {
  threadId: "t",
  personaId: null,
  settings: { replyOrder: "list" },
  cast: [
    { characterId: "a", position: 0, muted: false },
    { characterId: "s", position: 1, muted: false },
    { characterId: "b", position: 2, muted: false },
  ],
};
const cast = [member("a", "Ann"), member("s", "Sage", SAGE), member("b", "Bo")];
const user = { id: "u1", role: "user", content: [{ type: "text", text: "Hello" }] };
const reply = (id: string, speakerId: string, plan?: string[]) => ({
  id,
  role: "assistant",
  content: [{ type: "text", text: "..." }],
  metadata: { custom: { roleplay: { kind: "reply", speakerId, speakerName: speakerId, ...(plan ? { plan } : {}) } } },
});

test("a round is planned without an absent member and goes on past one who left mid-round", () => {
  const absent = absentIds(cast, (c) => presenceOf(c, () => (c.id === "s" ? "connection-missing" : null)));
  assert.deepEqual([...absent], ["s"]);
  assert.deepEqual(resolveSpeaker({ scene, cast, messages: [user] }), { speakerId: "a", plan: ["a", "s", "b"] });
  assert.deepEqual(resolveSpeaker({ scene, cast, messages: [user], absent }), { speakerId: "a", plan: ["a", "b"] });
  // Planned while Sage was here; by her turn she is not, so Bo is next.
  const round = [user, reply("r1", "a", ["a", "s", "b"])];
  assert.equal(nextInRound(round, scene), "s");
  assert.equal(nextInRound(round, scene, absent), "b");
});

test("an absent member asked by name is still the speaker, so the chat can say why they cannot answer", () => {
  const absent = new Set(["s"]);
  assert.deepEqual(resolveSpeaker({ scene, cast, messages: [user], requested: "s", absent }), { speakerId: "s" });
  // With nobody able to answer, the first choice is tried rather than the turn vanishing.
  const everyone = new Set(["a", "s", "b"]);
  assert.equal(resolveSpeaker({ scene, cast, messages: [user], absent: everyone })?.speakerId, "a");
  const solo: ChatScene = { ...scene, cast: [{ characterId: "s", position: 0, muted: false }] };
  assert.equal(resolveSpeaker({ scene: solo, cast: [cast[1]], messages: [user], absent })?.speakerId, "s");
});

test("saving keeps a whole binding and clears an empty or half-picked one", () => {
  const bound = toSavePayload({ ...blankDraft(), name: "Sage", modelBinding: SAGE });
  assert.deepEqual(bound.fields.modelBinding, SAGE);
  assert.ok(!bound.clear.includes("modelBinding"));
  for (const modelBinding of [null, { connectionId: "box-a", modelId: "" }]) {
    const cleared = toSavePayload({ ...blankDraft(), name: "Sage", modelBinding });
    assert.equal("modelBinding" in cleared.fields, false);
    assert.ok(cleared.clear.includes("modelBinding"));
  }
});

test("a reply records the connection and model its speaker's binding sent it to", () => {
  const stamped = { role: "assistant", metadata: { custom: { roleplay: { kind: "reply", speakerId: "s", servedBy: SAGE } } } };
  assert.deepEqual(servedByOf(stamped), SAGE);
  assert.equal(servedByOf(reply("r", "a")), null);
  assert.equal(servedByOf({ role: "assistant", metadata: { roleplay: { kind: "reply", speakerId: "s", servedBy: { connectionId: 1 } } } }), null);
});

test("the adapter settles the speaker before the model and never substitutes one", () => {
  const adapter = read("features/chat/api/chat-adapter.ts");
  const turn = adapter.indexOf("characterTurn = await resolveCharacterTurn({");
  const wait = adapter.indexOf("if (runtime.modelLoading && !boundModel) {");
  const overlay = adapter.indexOf("runtime = withBoundModel(");
  const prompt = adapter.indexOf("const characterRun = await prepareCharacterRun({");
  assert.ok(turn > 0 && turn < wait && wait < overlay && overlay < prompt);
  // A bound speaker needs no local model: neither wait applies to them.
  assert.match(adapter, /if \(!runtime\.params\.checkpoint && !boundModel\) \{/);
  // An absent speaker's turn is refused outright.
  assert.match(adapter, /speakerPresence\?\.kind === "absent"\) \{[\s\S]{0,400}?throw new Error\(notice\.title\);/);
  // The prompt is built for the speaker the model was chosen for, and the chat's own model is left alone.
  assert.match(adapter, /\.\.\.\(options\.pairId \? \{\} : \{ turn: characterTurn \}\),\s*servedBy: boundModel\?\.binding \?\? null,/);
  assert.match(adapter, /withBoundModel\([\s\S]{0,200}?\);\s*\/\/[^\n]*\n\s*runModelPersisted = true;/);
});

test("a bound run only ever changes its own copy of the chat's settings", () => {
  const overlay = read("features/chat/utils/bound-model-runtime.ts");
  assert.doesNotMatch(overlay, /setState|setCheckpoint|getState\(\)/);
  assert.match(overlay, /return \{ \.\.\.run, \.\.\.patch \};/);
});
