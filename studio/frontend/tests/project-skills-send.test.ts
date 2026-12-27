// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
register("./project-skills-resolver.mjs", import.meta.url);
window.dispatchEvent = () => true;
// A real channel would keep the process alive.
class FakeChannel {
  static open: Record<string, FakeChannel> = {};
  sent: unknown[] = [];
  heard: (event: { data: unknown }) => void = () => undefined;
  constructor(name: string) {
    FakeChannel.open[name] = this;
  }
  addEventListener(_type: string, listener: (event: { data: unknown }) => void) {
    this.heard = listener;
  }
  postMessage(data: unknown) {
    this.sent.push(data);
  }
}
Object.assign(globalThis, { BroadcastChannel: FakeChannel });
const { forgetProjectSkills, holdSendsFor, setChatSkillEnabled, settleChatSkills } = await import("../src/features/chat/api/project-skills.ts");
const { getSkillManifest } = await import("../src/features/chat/api/skills-api.ts");

test("a send right after turning a project's skill on waits for the new list", async () => {
  let on = false;
  globalThis.fetch = async (url, init) => {
    if (init?.method === "PUT") on = true;
    const skill = { name: "release", valid: true, shadowed: false, enabled: on };
    if (init?.method === "PUT") return Response.json(skill);
    await new Promise((resolve) => setTimeout(resolve, 20));
    return Response.json(String(url).startsWith("/api/skills?project_id=") ? [skill] : []);
  };
  const enabled = async () => (await settleChatSkills("p1", "hi")).map((skill) => skill.enabled);
  assert.deepEqual(await enabled(), [false]);
  void setChatSkillEnabled("release", true, "p1");
  assert.deepEqual(await enabled(), [true]);
});

test("a send right after a change in project settings waits for the save", async () => {
  let on = false;
  globalThis.fetch = async (url) => {
    const skill = { name: "release", valid: true, shadowed: false, enabled: on };
    return Response.json(String(url).startsWith("/api/skills?project_id=") ? [skill] : []);
  };
  const enabled = async () => (await settleChatSkills("p2", "hi")).map((skill) => skill.enabled);
  assert.deepEqual(await enabled(), [false]);
  holdSendsFor(new Promise((resolve) => setTimeout(resolve, 20)).then(() => {
    on = true;
    forgetProjectSkills("p2");
  }));
  assert.deepEqual(await enabled(), [true]);
  const panel = readFileSync(new URL("../src/features/chat/components/project-settings-panel.tsx", import.meta.url), "utf8");
  assert.match(panel, /onChange=\{\(next\) => holdSendsFor\(change\(next, skillsChanged\)\)\}/);
});

test("a skill turned on in another tab is in this tab's next send, and this tab tells the others", async () => {
  let on = false;
  globalThis.fetch = async (url, init) => {
    const skill = { name: "release", valid: true, shadowed: false, enabled: on };
    return Response.json(init?.method === "PUT" ? skill : String(url).includes("project_id=") ? [skill] : []);
  };
  const enabled = async () => (await settleChatSkills("p3", "hi")).map((skill) => skill.enabled);
  const channel = FakeChannel.open["unsloth-project-skills"];
  assert.deepEqual(await enabled(), [false]);
  on = true;
  channel.heard({ data: "p3" });
  assert.deepEqual(await enabled(), [true]);
  channel.sent.length = 0;
  await setChatSkillEnabled("release", true, "p3");
  forgetProjectSkills("p3");
  assert.deepEqual(channel.sent, ["p3", "p3"]);
});

test("pasted skill text comes from the project the chat is in", async () => {
  const asked: string[] = [];
  globalThis.fetch = async (url) => {
    asked.push(String(url));
    return Response.json({});
  };
  await getSkillManifest("release", "p 1");
  await getSkillManifest("release");
  assert.deepEqual(asked, ["/api/skills/release?project_id=p%201", "/api/skills/release"]);
});
