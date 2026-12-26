// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Bare `unsloth start` only targets 127.0.0.1:8888.

import { NOT_AUTO_PICKED_AGENTS } from "./coding-agent-list.ts";

const DEFAULT_STUDIO_PORT = "8888";
const DEFAULT_AGENT = "claude";
const SAFE_SHELL_ARG_PATTERN = /^[A-Za-z0-9_./:@%+=,-]+$/;

export type AgentCommandOs = "unix" | "windows";

export const shSingle = (value: string): string =>
  value.replace(/'/g, "'\\''");
export const psSingle = (value: string): string => value.replace(/'/g, "''");

export function quoteShellArg(value: string, os: AgentCommandOs): string {
  if (SAFE_SHELL_ARG_PATTERN.test(value)) {
    return value;
  }
  return os === "windows" ? `'${psSingle(value)}'` : `'${shSingle(value)}'`;
}

export function normalizeHost(host: string): string {
  const lower = host.toLowerCase();
  return lower.startsWith("[") && lower.endsWith("]") ? lower.slice(1, -1) : lower;
}

// localhost can resolve to ::1, which the CLI never probes.
function isDefaultLocalHost(host: string): boolean {
  return host === "127.0.0.1";
}

// Mirrors is_loopback_url in unsloth_cli/_inference.py.
export function isLoopbackHost(host: string): boolean {
  if (host === "localhost" || host === "::1") return true;
  const octets = host.split(".");
  return (
    octets.length === 4 &&
    octets[0] === "127" &&
    octets.every((o) => /^\d{1,3}$/.test(o) && Number(o) <= 255)
  );
}

export function buildAgentCommand(
  base: string | null | undefined,
  key: string | null | undefined,
  os: AgentCommandOs,
  agent: string = DEFAULT_AGENT,
): string {
  const bare = `unsloth start ${agent}`;

  let url: URL | null = null;
  try {
    if (base) url = new URL(base);
  } catch {
    url = null;
  }
  if (!url) return bare;

  const host = normalizeHost(url.hostname);
  const loopback = isLoopbackHost(host);
  // HTTPS needs a URL: the bare command probes plain HTTP.
  if (url.protocol === "http:" && isDefaultLocalHost(host) && url.port === DEFAULT_STUDIO_PORT) {
    return bare;
  }

  const studioUrl = url.origin;
  const sentKey = loopback ? null : key;
  if (os === "windows") {
    // $env: would outlive this command, and Windows hides arguments from other users.
    const cmd = sentKey ? `${bare} --api-key ${sentKey}` : bare;
    return `$env:UNSLOTH_STUDIO_URL="${studioUrl}"; ${cmd}`;
  }
  // `ps` shows arguments to every user on the machine, but not the environment.
  const keyEnv = sentKey ? `UNSLOTH_API_KEY=${sentKey} ` : "";
  return `UNSLOTH_STUDIO_URL=${studioUrl} ${keyEnv}${bare}`;
}

export interface AgentShellCommands {
  primary: string;
  doctor: string;
  subagent: string;
  remoteSetup: string;
  passThrough: string[];
  dryRun: string;
}

const REMOTE_SETUP_COMMANDS: Record<AgentCommandOs, string> = {
  unix: `export UNSLOTH_STUDIO_URL=https://studio.example.com
export UNSLOTH_API_KEY=sk-unsloth-...
unsloth start claude`,
  windows: `$env:UNSLOTH_STUDIO_URL = "https://studio.example.com"
$env:UNSLOTH_API_KEY = "sk-unsloth-..."
unsloth start claude`,
};

function appendCommand(command: string, args: string): string {
  return args ? `${command} ${args}` : command;
}

export function buildAgentShellCommands(
  base: string | null | undefined,
  os: AgentCommandOs,
  agent: string,
  modelArgs: string,
  // A stale key would overwrite the CLI's cached working one.
  freshKey: string | null = null,
): AgentShellCommands {
  const primaryBase = buildAgentCommand(base, freshKey, os, agent);
  return {
    primary: appendCommand(primaryBase, modelArgs),
    doctor: buildAgentCommand(base, null, os, `doctor ${agent} --json`),
    subagent: appendCommand(
      `${primaryBase} --as-subagent`,
      modelArgs,
    ),
    remoteSetup: REMOTE_SETUP_COMMANDS[os],
    passThrough: [
      `${buildAgentCommand(base, null, os, "claude")} --continue`,
      `${buildAgentCommand(base, null, os, "codex")} --persist resume --last`,
    ],
    dryRun: `${buildAgentCommand(base, null, os, "claude")} --no-launch`,
  };
}

// `isGguf` below means GGUF or MLX.
export const GGUF_ONLY_AGENTS: readonly string[] = ["codex", "claude"];

export function agentRunsOnActiveModel(
  agent: string,
  isGguf: boolean,
): boolean {
  return isGguf || !GGUF_ONLY_AGENTS.includes(agent);
}

export const UNIVERSAL_AGENT = "opencode";

export function fallbackAgent(
  isGguf: boolean,
  offered: readonly string[] = [],
): string | null {
  const runs = (agent: string) => agentRunsOnActiveModel(agent, isGguf);
  if (offered.length === 0) {
    return runs(DEFAULT_AGENT) ? DEFAULT_AGENT : UNIVERSAL_AGENT;
  }
  for (const preference of [DEFAULT_AGENT, UNIVERSAL_AGENT]) {
    if (offered.includes(preference) && runs(preference)) {
      return preference;
    }
  }
  return offered.find(runs) ?? null;
}

export function pickCompatibleAgent(
  detectedAgents: readonly string[],
  currentAgent: string,
  isGguf: boolean,
  offered: readonly string[] = [],
): string | null {
  const preferred = detectedAgents.find(
    (agent) =>
      !NOT_AUTO_PICKED_AGENTS.has(agent) &&
      agentRunsOnActiveModel(agent, isGguf),
  );
  if (preferred) {
    return preferred;
  }
  return agentRunsOnActiveModel(currentAgent, isGguf)
    ? null
    : fallbackAgent(isGguf, offered);
}

export function resolveGgufCompatibility(
  fromStore: boolean | null,
  fromServer: boolean | null,
): boolean | null {
  return fromServer ?? fromStore;
}

export function statusGgufVerdict(
  resident: string | null | undefined,
  isGguf: boolean | null | undefined,
  isMlx?: boolean | null,
): boolean | null {
  if (resident == null || isGguf == null) return null;
  return isGguf || isMlx === true;
}

export function sameBaseModelId(a: string, b: string): boolean {
  const base = (id: string) => id.trim().toLowerCase().split(":")[0];
  return (
    a.trim().toLowerCase() === b.trim().toLowerCase() || base(a) === base(b)
  );
}

export function verdictDescribesModel(
  resident: string | null | undefined,
  named: string | null | undefined,
): boolean {
  if (resident == null || named == null) return true;
  return sameBaseModelId(resident, named);
}

export interface StatusAnswer {
  resident: string | null;
  isGguf: boolean | null;
}

export function compatibilityFromSources(
  fromStore: boolean | null,
  status: StatusAnswer | null,
  namedModel: string | null,
): boolean | null {
  if (status === null) {
    return fromStore;
  }
  if (!verdictDescribesModel(status.resident, namedModel)) {
    return null;
  }
  return resolveGgufCompatibility(fromStore, status.isGguf);
}

// A root-loaded MLX model stays on root: a folder would reload it at another precision.
export function pickAgentVariant(
  available: ReadonlySet<string>,
  choice: {
    remembered: string | null;
    preferred: string | null;
    defaultVariant: string | null | undefined;
    first: string | null;
    keepRoot: boolean;
  },
): string | null {
  const offered = (variant: string | null | undefined) =>
    variant && available.has(variant) ? variant : null;
  const remembered = offered(choice.remembered);
  if (remembered || choice.keepRoot) {
    return remembered;
  }
  return (
    offered(choice.preferred) ?? offered(choice.defaultVariant) ?? choice.first
  );
}
