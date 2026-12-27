// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MCP_PRESETS } from "../chat/mcp-presets.ts";
import { normalizeMcpUrl } from "../chat/mcp-server-url.ts";
import { ChromeIcon, Folder01Icon, GitBranchIcon, MaskTheater01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

export interface ServerPick {
  id: string;
  name: string;
  description: string;
  group: "popular" | "developers";
  icon?: IconSvgElement;
  spec: { command: string; args: string[] } | { url: string };
  /** Its GitHub project, so a link to it opens this review. */
  project: string;
  /** `{folder}` stands for the one the server was given: a model cannot guess it. */
  prompts: string[];
}

export const FOLDER = "{folder}";

const PRESET_PROMPTS: Record<string, string[]> = {
  "unsloth-docs": ["How do I train a model on my own chats with Unsloth?", "Which file should I use to run a model on this computer?"],
  context7: ["Show me how to stream a response with the latest FastAPI.", "What changed in the newest React release?"],
};

const PRESET_PROJECTS: Record<string, string> = { context7: "upstash/context7" };

// Only servers their makers still maintain.
const listPicks = (): ServerPick[] => [
  {
    id: "playwright",
    name: "Playwright",
    description: "Open and use websites for you.",
    group: "popular",
    icon: MaskTheater01Icon,
    spec: { command: "npx", args: ["-y", "@playwright/mcp@latest"] },
    project: "microsoft/playwright-mcp",
    prompts: ["Open unsloth.ai and tell me what is on the page.", "Check that the links on my local site work."],
  },
  {
    id: "files",
    name: "Files",
    description: "Read and edit files in a folder you choose.",
    group: "popular",
    icon: Folder01Icon,
    spec: { command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", FOLDER] },
    project: "modelcontextprotocol/servers/src/filesystem",
    prompts: [`List the files in ${FOLDER}`, `Suggest a tidier way to name the files in ${FOLDER}`],
  },
  ...MCP_PRESETS.flatMap((preset) =>
    preset.description
      ? [{
          id: preset.id, name: preset.displayName, description: preset.description, group: "popular" as const,
          spec: { url: preset.url }, project: PRESET_PROJECTS[preset.id] ?? "", prompts: PRESET_PROMPTS[preset.id] ?? [],
        }]
      : [],
  ),
  {
    id: "chrome-devtools",
    name: "Chrome DevTools",
    description: "Find out why a page is slow or broken.",
    group: "developers",
    icon: ChromeIcon,
    spec: { command: "npx", args: ["-y", "chrome-devtools-mcp@latest"] },
    project: "chromedevtools/chrome-devtools-mcp",
    prompts: ["Why is my local site slow to load?", "Open my local site and list the console errors."],
  },
  {
    id: "git",
    name: "Git",
    description: "Look through a project's history.",
    group: "developers",
    icon: GitBranchIcon,
    spec: { command: "uvx", args: ["mcp-server-git", "--repository", FOLDER] },
    project: "modelcontextprotocol/servers/src/git",
    prompts: [`What changed in the last five commits in ${FOLDER}`, `Summarize my uncommitted changes in ${FOLDER}`],
  },
];

let picks: readonly ServerPick[] | undefined;
// Built on first use: the presets may not be loaded yet while modules import each other.
export const serverPicks = (): readonly ServerPick[] => (picks ??= listPicks());

export const needsFolder = (pick: ServerPick) => "args" in pick.spec && pick.spec.args.includes(FOLDER);

export const pickConfig = (pick: ServerPick): string => JSON.stringify({ mcpServers: { [pick.name]: pick.spec } });

/** One server per folder, so the folder tells them apart in a list. */
export function namedForFolder(name: string, folder: string): string {
  const last = folder.trim().replace(/[\\/]+$/, "").split(/[\\/]/).pop();
  return last ? `${name} · ${last}` : name;
}

const fixedPart = (spec: { command: string; args: string[] }) =>
  [spec.command, ...spec.args.filter((arg) => arg !== FOLDER)].join(" ");

export function pickForUrl(url: string): ServerPick | undefined {
  return serverPicks().find(({ spec }) => {
    if ("url" in spec) return normalizeMcpUrl(spec.url) === normalizeMcpUrl(url);
    const fixed = fixedPart(spec);
    return url === fixed || url.startsWith(`${fixed} `);
  });
}

/** What to try first with a server: the text to show, short, and the text to send, with its whole folder. */
export function firstPrompts(pick: ServerPick, url: string): { shown: string; sent: string }[] {
  const folder = "args" in pick.spec ? url.slice(fixedPart(pick.spec).length).trim().replace(/^(["'])(.*)\1$/, "$2") : "";
  const name = folder.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || folder;
  return pick.prompts.map((prompt) => ({
    shown: prompt.replace(FOLDER, () => name),
    sent: prompt.replace(FOLDER, () => folder),
  }));
}

export const pickForProject = (project: string): ServerPick | undefined =>
  serverPicks().find((pick) => pick.project !== "" && pick.project === project);
