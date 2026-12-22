// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SKIP = new Set(
  "a an the to of in on at for and or me my i you your please with if is are it this that every each day".split(
    " ",
  ),
);

/** Same shape as the backend's slugs, so a job's name can be checked before it is sent. */
const slug = (text: string) =>
  text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");

/** A short free name from what the job does ("Send me the morning news" -> send-morning-news). */
export function jobName(goal: string, taken: readonly string[]): string {
  const words = slug(goal.trim().split("\n")[0]).split("-").filter(Boolean);
  const telling = words.filter((word) => !SKIP.has(word));
  const name =
    (telling.length ? telling : words).slice(0, 3).join("-").slice(0, 40) ||
    "job";
  const used = new Set([...taken, "heartbeat"]);
  let free = name;
  for (let n = 2; used.has(free); n++) free = `${name}-${n}`;
  return free;
}

export const jobTitle = (name: string) =>
  name.charAt(0).toUpperCase() + name.slice(1).replaceAll("-", " ");
