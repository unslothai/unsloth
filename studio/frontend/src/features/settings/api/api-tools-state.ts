// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ApiToolsSettings = { enableTools: boolean; enableMcp: boolean };

export type ApiToolsResponse = {
  // biome-ignore lint/style/useNamingConvention: API schema
  enable_tools?: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  enable_mcp?: boolean;
};

// Tools are on unless the server says otherwise; MCP is off unless it says so.
export function normalizeApiTools(json: ApiToolsResponse): ApiToolsSettings {
  return {
    enableTools: json.enable_tools !== false,
    enableMcp: json.enable_mcp === true,
  };
}
