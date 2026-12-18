// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Which side of the connection the Tools pill runs code on. `code_execution` runs in the
 *  provider's own sandbox and is billed by them; `python` / `terminal` are Unsloth's tools and
 *  run on the machine Unsloth is installed on. They are two different trust boundaries, so which
 *  one a stored toggle means must not change underneath the user. Until Unsloth's tool loop
 *  reached the general external providers, only openai_codex carried studio_tools, so the pill on
 *  an OpenAI or Anthropic connection always resolved to the provider's sandbox; now the same
 *  persisted `true` would resolve to local execution. The rule: a connection with its own sandbox
 *  keeps it, and a model there that cannot use it runs nothing rather than falling back to the
 *  user's machine. Unsloth's local tools are for connections with no sandbox at all. */

export interface CodeToolPlacementInput {
  /** The composer's Tools pill (persisted as unsloth_chat_code_tools_enabled). */
  codeToolsEnabled: boolean;
  /** Per-tool picker (#23368): local tools to offer. Null/omitted = all of them. */
  allowedLocalTools?: readonly string[] | null;
  /** This provider AND this model expose the provider's own code sandbox. */
  hostedCodeExecutionForThisTurn: boolean;
  /** This provider type ships a code sandbox at all, model aside. */
  providerHostsCodeExecution: boolean;
}

export interface CodeToolNames {
  /** Unsloth tool names, executed on this machine by the Unsloth tool loop. */
  local: string[];
  /** Provider builtin names, executed and billed by the provider. */
  hosted: string[];
}

export function selectCodeToolNames(input: CodeToolPlacementInput): CodeToolNames {
  if (!input.codeToolsEnabled) return { local: [], hosted: [] };
  if (input.hostedCodeExecutionForThisTurn) return { local: [], hosted: ["code_execution"] };
  if (input.providerHostsCodeExecution) return { local: [], hosted: [] };
  // edit_file is local-only: hosted execution keeps files in the provider's sandbox.
  const local = ["python", "terminal", "edit_file", "view_image"];
  return {
    local:
      input.allowedLocalTools == null
        ? local
        : local.filter((name) => input.allowedLocalTools!.includes(name)),
    hosted: [],
  };
}

/** Whether the Tools pill can do anything on this connection, so the composer can offer it and a
 *  stored preference can be restored. Read out of the placement itself rather than restated,
 *  because the two must not drift: a pill offered where the placement runs nothing is a toggle
 *  the user turns on to no effect. That is the case for a model on a sandbox-owning provider
 *  that cannot use it. */
export function codeToolCanRun(input: {
  hostedCodeExecutionForThisTurn: boolean;
  providerHostsCodeExecution: boolean;
  /** This provider AND model can run Unsloth's own tools through the loop. */
  supportsStudioTools: boolean;
}): boolean {
  const names = selectCodeToolNames({
    codeToolsEnabled: true,
    hostedCodeExecutionForThisTurn: input.hostedCodeExecutionForThisTurn,
    providerHostsCodeExecution: input.providerHostsCodeExecution,
  });
  if (names.hosted.length > 0) return true;
  return names.local.length > 0 && input.supportsStudioTools;
}

export function selectedToolsRunInStudio(input: {
  toolsEnabled: boolean;
  codeToolsEnabled: boolean;
  mcpEnabledForChat: boolean;
  enabledMcpServers: number;
  deepResearchEnabled: boolean;
  external: boolean;
  supportsStudioTools: boolean;
  hostedCodeExecutionForThisTurn: boolean;
  providerHostsCodeExecution: boolean;
}): boolean {
  if (input.external && !input.supportsStudioTools) return false;
  const mcpOn = input.mcpEnabledForChat && input.enabledMcpServers > 0;
  if (mcpOn || input.toolsEnabled || input.deepResearchEnabled) return true;
  return input.external ? selectCodeToolNames(input).local.length > 0 : input.codeToolsEnabled;
}
