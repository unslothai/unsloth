// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A slash command, answered locally; a message with files is never a command. */
export function isClawCommand(text: string, fileCount: number): boolean {
  return fileCount === 0 && /^\/[a-z]/i.test(text.trim());
}

export interface ClawCommand {
  command: string;
  key: string;
  arg?: { key: string } | { text: string };
}

export const CLAW_COMMANDS: readonly ClawCommand[] = [
  { command: "/help", key: "help" },
  { command: "/status", key: "status" },
  { command: "/context", key: "context" },
  { command: "/jobs", key: "jobs" },
  { command: "/run", key: "run", arg: { key: "nameArg" } },
  { command: "/pause", key: "pause", arg: { key: "nameArg" } },
  { command: "/resume", key: "resume", arg: { key: "nameArg" } },
  { command: "/delete", key: "delete", arg: { key: "nameArg" } },
  { command: "/heartbeat", key: "heartbeat", arg: { text: "on|off" } },
  { command: "/model", key: "model", arg: { key: "idArg" } },
  { command: "/training", key: "training" },
  { command: "/research", key: "research", arg: { key: "questionArg" } },
  { command: "/skills", key: "skills" },
  { command: "/stop", key: "stop" },
  { command: "/retry", key: "retry" },
  { command: "/new", key: "new" },
];

export function matchingCommands(text: string): readonly ClawCommand[] {
  const match = /^\/([a-z]*)$/i.exec(text);
  if (!match) return [];
  const word = `/${match[1].toLowerCase()}`;
  return CLAW_COMMANDS.filter((item) => item.command.startsWith(word));
}

/** Opens the Skills dialog, as /skills does in Chat; Telegram answers it with a list. */
export function isSkillsCommand(text: string): boolean {
  return /^\/skills\s*$/i.test(text.trim());
}

export function isHelpCommand(text: string): boolean {
  return /^\/help\s*$/i.test(text.trim());
}

