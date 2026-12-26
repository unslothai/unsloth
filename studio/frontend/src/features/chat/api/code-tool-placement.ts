// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A provider with its own sandbox never falls back to running code locally. */

export interface CodeToolPlacementInput {
  codeToolsEnabled: boolean;
  hostedCodeExecutionForThisTurn: boolean;
  providerHostsCodeExecution: boolean;
}

export interface CodeToolNames {
  local: string[];
  hosted: string[];
}

export function selectCodeToolNames(input: CodeToolPlacementInput): CodeToolNames {
  if (!input.codeToolsEnabled) return { local: [], hosted: [] };
  if (input.hostedCodeExecutionForThisTurn) return { local: [], hosted: ["code_execution"] };
  if (input.providerHostsCodeExecution) return { local: [], hosted: [] };
  return { local: ["python", "terminal", "edit_file", "view_image"], hosted: [] };
}

export function codeToolCanRun(input: {
  hostedCodeExecutionForThisTurn: boolean;
  providerHostsCodeExecution: boolean;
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
