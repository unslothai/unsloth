// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UNSLOTH_STUDIO_TOOLS_MCP_URL } from "./mcp-server-url";

export type McpPreset = {
  id: string;
  displayName: string;
  url: string;
  label?: string;
  description?: string;
  hint?: string;
  disablesWebSearch?: boolean;
};

// Unsloth's tools, then keyless remote presets (rate-limited); Hugging Face runs anonymously.
export const MCP_PRESETS: readonly McpPreset[] = [
  {
    id: "unsloth-studio",
    displayName: "Unsloth",
    url: UNSLOTH_STUDIO_TOOLS_MCP_URL,
    label: "Unsloth (this app)",
  },
  {
    id: "unsloth-docs",
    displayName: "Unsloth Docs",
    url: "https://unsloth.ai/docs/~gitbook/mcp",
    description: "Search the Unsloth documentation.",
  },
  {
    id: "context7",
    displayName: "Context7",
    url: "https://mcp.context7.com/mcp",
    label: "Context7 (Realtime Docs)",
    description: "Look up current docs for any library.",
  },
  {
    id: "huggingface",
    displayName: "Hugging Face",
    url: "https://huggingface.co/mcp",
  },
];
