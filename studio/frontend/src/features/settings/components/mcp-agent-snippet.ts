// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type AgentCommandOs, quoteShellArg } from "./agent-command.ts";

export const MCP_SERVER_NAME = "unsloth-studio";
export const MCP_API_KEY_ENV = "UNSLOTH_API_KEY";

export const MCP_SHELL_AGENT_IDS: ReadonlySet<string> = new Set([
  "claude",
  "codex",
]);

export type McpSnippet = {
  text: string;
  configPath: string | null;
  readsKeyEnv: boolean;
};

export function mcpEndpointUrl(base: string | null | undefined): string | null {
  if (!base) {
    return null;
  }
  try {
    const url = new URL(base);
    if (url.protocol !== "http:" && url.protocol !== "https:") {
      return null;
    }
    // Studio redirects bare /mcp; clients may not follow that on POST.
    return `${url.origin}/mcp/`;
  } catch {
    return null;
  }
}

const quoted = (value: string): string => JSON.stringify(value);

function claudeSnippet(
  url: string,
  os: AgentCommandOs,
  apiKey: string | null,
): string {
  const command = `claude mcp add --transport http --scope user ${MCP_SERVER_NAME} ${quoteShellArg(url, os)}`;
  const token = apiKey ?? `\${${MCP_API_KEY_ENV}}`;
  return `${command} --header ${quoteShellArg(`Authorization: Bearer ${token}`, os)}`;
}

function codexSnippet(url: string, os: AgentCommandOs): string {
  // Codex takes only the env var name, never the key.
  return [
    `codex mcp add ${MCP_SERVER_NAME} --url ${quoteShellArg(url, os)} --bearer-token-env-var ${MCP_API_KEY_ENV}`,
    `# Optional, for long jobs, in ~/.codex/config.toml under [mcp_servers.${MCP_SERVER_NAME}]:`,
    "# tool_timeout_sec = 300",
  ].join("\n");
}

function opencodeSnippet(url: string, apiKey: string | null): string {
  const config = {
    mcp: {
      [MCP_SERVER_NAME]: {
        type: "remote",
        url,
        oauth: false,
        headers: {
          Authorization: `Bearer ${apiKey ?? `{env:${MCP_API_KEY_ENV}}`}`,
        },
      },
    },
  };
  return JSON.stringify(config, null, 2);
}

function hermesSnippet(url: string, apiKey: string | null): string {
  const token = apiKey ?? `\${${MCP_API_KEY_ENV}}`;
  return [
    "mcp_servers:",
    "  unsloth_studio:",
    `    url: ${quoted(url)}`,
    "    headers:",
    `      Authorization: ${quoted(`Bearer ${token}`)}`,
    "# Then run /reload-mcp in Hermes",
  ].join("\n");
}

function openclawSnippet(url: string, apiKey: string | null): string {
  const config = {
    mcp: {
      servers: {
        [MCP_SERVER_NAME]: {
          url,
          // url servers default to SSE.
          transport: "streamable-http",
          requestTimeoutMs: 300000,
          headers: {
            Authorization: `Bearer ${apiKey ?? `\${${MCP_API_KEY_ENV}}`}`,
          },
        },
      },
    },
  };
  return JSON.stringify(config, null, 2);
}

function vibeSnippet(url: string): string {
  return [
    "[[mcp_servers]]",
    'name = "unsloth_studio"',
    'transport = "streamable-http"',
    `url = ${quoted(url)}`,
    "tool_timeout_sec = 300",
    "",
    "[mcp_servers.auth]",
    'type = "static"',
    `api_key_env = "${MCP_API_KEY_ENV}"`,
    'api_key_header = "Authorization"',
    'api_key_format = "Bearer {token}"',
  ].join("\n");
}

function dshSnippet(url: string, apiKey: string | null): string {
  // dsh lacks ${VAR} substitution.
  const authorization = apiKey
    ? quoted(`Bearer ${apiKey}`)
    : `!!js '\`Bearer \${process.env.${MCP_API_KEY_ENV}}\`'`;
  return [
    "- insert:",
    "    - id: mcp-unsloth-studio",
    "      name: '@deepseek-ai/dsh-mcp-client'",
    "      config:",
    `        serverName: ${MCP_SERVER_NAME}`,
    "        transport: streamable-http",
    `        url: ${quoted(url)}`,
    "        headers:",
    `          Authorization: ${authorization}`,
  ].join("\n");
}

type Builder = (url: string, os: AgentCommandOs, key: string | null) => string;

const BUILDERS = new Map<string, Builder>([
  ["claude", claudeSnippet],
  ["codex", codexSnippet],
  ["opencode", (url, _os, apiKey) => opencodeSnippet(url, apiKey)],
  ["hermes", (url, _os, apiKey) => hermesSnippet(url, apiKey)],
  ["openclaw", (url, _os, apiKey) => openclawSnippet(url, apiKey)],
  ["vibe", vibeSnippet],
  ["dsh", (url, _os, apiKey) => dshSnippet(url, apiKey)],
]);

const CONFIG_PATHS: Record<string, string> = {
  opencode: "~/.config/opencode/opencode.json",
  hermes: "~/.hermes/config.yaml",
  openclaw: "~/.openclaw/openclaw.json",
  vibe: "~/.vibe/config.toml",
  dsh: "~/.dsh/cordis.patch.yml",
};

// These read the key from UNSLOTH_API_KEY even when one is passed.
const ENV_ONLY_AGENT_IDS: ReadonlySet<string> = new Set(["codex", "vibe"]);

export function hasMcpSnippet(agentId: string): boolean {
  return BUILDERS.has(agentId);
}

export function buildMcpSnippet(
  agentId: string,
  base: string | null | undefined,
  os: AgentCommandOs,
  apiKey: string | null = null,
): McpSnippet | null {
  const url = mcpEndpointUrl(base);
  const build = BUILDERS.get(agentId);
  if (!(url && build)) {
    return null;
  }
  const key = apiKey || null;
  return {
    text: build(url, os, key),
    configPath: CONFIG_PATHS[agentId] ?? null,
    readsKeyEnv: key === null || ENV_ONLY_AGENT_IDS.has(agentId),
  };
}
