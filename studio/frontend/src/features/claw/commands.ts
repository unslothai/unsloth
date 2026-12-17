// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A slash command for the claw (answered without the model, at this window), not a message. A
 * message with files is a message, whatever its text starts with, as on Telegram. */
export function isClawCommand(text: string, fileCount: number): boolean {
  return fileCount === 0 && /^\/[a-z]/i.test(text.trim());
}

export interface ClawCommand {
  /** As typed, e.g. "/run". */
  command: string;
  /** Key under claw.commands for its description. */
  key: string;
  /** What follows it: a key under claw.commands for a placeholder word, or literal text. */
  arg?: { key: string } | { text: string };
}

/** The commands core/claw/commands.py answers (its HELP list, in that order); a test keeps the two
 * lists the same. Their descriptions are translated here, since the backend's are English. */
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
  { command: "/stop", key: "stop" },
  { command: "/retry", key: "retry" },
  { command: "/new", key: "new" },
];

/** The commands to offer for what is typed: everything for "/", those starting with the word so
 * far, and none once the word is followed by a space (the command is chosen) or for plain text. */
export function matchingCommands(text: string): readonly ClawCommand[] {
  const match = /^\/([a-z]*)$/i.exec(text);
  if (!match) return [];
  const word = `/${match[1].toLowerCase()}`;
  return CLAW_COMMANDS.filter((item) => item.command.startsWith(word));
}

/** "/help" asks for the list the window already has: shown here, translated, not sent. */
export function isHelpCommand(text: string): boolean {
  return /^\/help\s*$/i.test(text.trim());
}

