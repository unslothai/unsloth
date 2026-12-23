// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MCP_PRESETS } from "@/features/chat/mcp-presets";
import { ChromeIcon, Folder01Icon, GitBranchIcon, MaskTheater01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

export interface ServerPick {
  id: string;
  name: string;
  description: string;
  icon?: IconSvgElement;
  /** A `{folder}` argument is asked for first. */
  spec: { command: string; args: string[] } | { url: string };
  prompts: string[];
}

const PRESET_PROMPTS: Record<string, string[]> = {
  "unsloth-docs": ["How do I train a model on my own chats with Unsloth?", "Which file should I use to run a model on this computer?"],
  context7: ["Show me how to stream a response with the latest FastAPI.", "What changed in the newest React release?"],
};

// Kept by hand: only servers their makers still maintain.
export const SERVER_PICKS: readonly ServerPick[] = [
  {
    id: "playwright",
    name: "Playwright",
    description: "Use and test web pages.",
    icon: MaskTheater01Icon,
    spec: { command: "npx", args: ["-y", "@playwright/mcp@latest"] },
    prompts: ["Open unsloth.ai and tell me what is on the page.", "Check that the links on my local site work."],
  },
  {
    id: "chrome-devtools",
    name: "Chrome DevTools",
    description: "Debug slow or broken pages.",
    icon: ChromeIcon,
    spec: { command: "npx", args: ["-y", "chrome-devtools-mcp@latest"] },
    prompts: ["Why is my local site slow to load?", "Open my local site and list the console errors."],
  },
  {
    id: "files",
    name: "Files",
    description: "Work in a folder you choose.",
    icon: Folder01Icon,
    spec: { command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", "{folder}"] },
    prompts: ["What is in this folder?", "Suggest a tidier way to name these files."],
  },
  {
    id: "git",
    name: "Git",
    description: "Read a repository's history.",
    icon: GitBranchIcon,
    spec: { command: "uvx", args: ["mcp-server-git", "--repository", "{folder}"] },
    prompts: ["What changed in the last five commits?", "Summarise my uncommitted changes."],
  },
  ...MCP_PRESETS.flatMap((preset) =>
    preset.description
      ? [{
          id: preset.id, name: preset.displayName, description: preset.description,
          spec: { url: preset.url }, prompts: PRESET_PROMPTS[preset.id] ?? [],
        }]
      : [],
  ),
];

export const needsFolder = (pick: ServerPick) => "args" in pick.spec && pick.spec.args.includes("{folder}");

export function pickConfig(pick: ServerPick, folder = ""): string {
  const spec = "args" in pick.spec
    ? { ...pick.spec, args: pick.spec.args.map((arg) => (arg === "{folder}" ? folder.trim() : arg)) }
    : pick.spec;
  return JSON.stringify({ mcpServers: { [pick.name]: spec } });
}
