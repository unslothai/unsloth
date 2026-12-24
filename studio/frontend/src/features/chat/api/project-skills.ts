// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useSkillsSwitchStore } from "../stores/skills-switch-store";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { notifyChatProjectsUpdated } from "./chat-api";
import {
  type SkillRecord,
  fetchProjectSkills,
  getSkillsSnapshot,
  putSkillEnabled,
  setSkillEnabled,
  settleSkillsForText,
  useSkillsCatalog,
} from "./skills-api";
import { skillMentionNames } from "./skill-tools";

/** `from` is the global list it was read beside: a newer one means the skills changed, so read again. */
type Entry = { skills: readonly SkillRecord[]; from: readonly SkillRecord[] };

const useProjectSkillsStore = create<Record<string, Entry>>(() => ({}));
const latest = new Map<string, number>();
const WAIT_MS = 3000;
// A send waits for these, or a skill picked just before it could go out still off.
const saving = new Set<Promise<unknown>>();

export function holdSendsFor(change: Promise<unknown>): void {
  const done = () => saving.delete(change);
  saving.add(change);
  void change.then(done, done);
}

async function load(projectId: string): Promise<readonly SkillRecord[]> {
  const mine = (latest.get(projectId) ?? 0) + 1;
  latest.set(projectId, mine);
  const from = getSkillsSnapshot().skills;
  const skills = await fetchProjectSkills(projectId);
  if (latest.get(projectId) === mine) useProjectSkillsStore.setState({ [projectId]: { skills, from } });
  return skills;
}

function forget(projectId: string): void {
  latest.set(projectId, (latest.get(projectId) ?? 0) + 1);
  useProjectSkillsStore.setState(({ [projectId]: _, ...rest }) => rest, true);
}

const otherTabs = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("unsloth-project-skills");
otherTabs?.addEventListener("message", (event: MessageEvent<string>) => forget(event.data));

export function forgetProjectSkills(projectId: string): void {
  forget(projectId);
  otherTabs?.postMessage(projectId);
}

export function useChatSkills(): { skills: readonly SkillRecord[]; loading: boolean; projectId: string | null } {
  const { skills, loading, initialized } = useSkillsCatalog();
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const entry = useProjectSkillsStore((state) => (projectId ? state[projectId] : undefined));
  const stale = Boolean(projectId) && initialized && entry?.from !== skills;
  useEffect(() => {
    if (projectId && stale) void load(projectId).catch(() => undefined);
  }, [projectId, stale, skills]);
  return { skills: entry?.skills ?? skills, loading: loading || (stale && !entry), projectId };
}

/** The same list for a send, re-read when it could be out of date. */
export async function settleChatSkills(projectId: string | null, text: string): Promise<readonly SkillRecord[]> {
  await settleSkillsForText(text);
  if (!projectId) return getSkillsSnapshot().skills;
  const deadline = new Promise<void>((resolve) => setTimeout(resolve, WAIT_MS));
  await Promise.race([Promise.allSettled([...saving]), deadline]);
  const entry = useProjectSkillsStore.getState()[projectId];
  const usable = new Set(entry?.skills.filter((s) => s.valid && !s.shadowed && s.enabled).map((s) => s.name));
  if (entry && entry.from === getSkillsSnapshot().skills && skillMentionNames(text).every((name) => usable.has(name))) {
    return entry.skills;
  }
  const fallback = entry?.skills ?? getSkillsSnapshot().skills;
  return Promise.race([
    load(projectId).catch(() => fallback),
    deadline.then(() => fallback),
  ]);
}

export async function setChatSkillEnabled(name: string, enabled: boolean, projectId: string | null): Promise<void> {
  if (!projectId) {
    await setSkillEnabled(name, enabled);
    return;
  }
  const change = putSkillEnabled(name, enabled, projectId).then(async () => {
    notifyChatProjectsUpdated();
    otherTabs?.postMessage(projectId);
    if (enabled) useSkillsSwitchStore.getState().setOn(true);
    await load(projectId).catch(() => forgetProjectSkills(projectId));
  });
  holdSendsFor(change);
  await change;
  void refreshContextUsage({ invalidate: true });
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    latest.clear();
    useProjectSkillsStore.setState({}, true);
  });
}
