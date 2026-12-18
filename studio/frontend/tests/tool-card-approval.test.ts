// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import * as toolText from "../src/components/assistant-ui/tool-arg-text.ts";
import * as mcpNames from "../src/features/chat/utils/mcp-tool-name.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const cards = new URL("../src/components/assistant-ui/", import.meta.url);
let part: Record<string, unknown>;
const { ToolFallbackTrigger } = loadWithStubs<
  typeof import("../src/components/assistant-ui/tool-fallback.tsx")
>(new URL("tool-fallback.tsx", cards), {
  react: React,
  "react/jsx-runtime": jsxRuntime,
  "@assistant-ui/react": {
    useAuiState: (select: (s: { part: unknown }) => unknown) => select({ part }),
  },
  "./tool-arg-text": toolText,
  "@/features/chat/utils/mcp-tool-name": mcpNames,
  "@/components/ui/unmeasured-collapsible": { UnmeasuredCollapsibleTrigger: "button" },
  "@/lib/utils": { cn: () => "" },
  "@hugeicons/react": { HugeiconsIcon: () => null },
  "@hugeicons/core-free-icons": {},
  "lucide-react": {},
  "@/lib/chevron-icons": {},
  "@/components/ui/button": {},
  "@/components/ui/spinner": {},
  "@/features/chat/stores/chat-preferences-store": {},
  "@/components/assistant-ui/use-intent-aware-autoscroll": {},
  "@/hooks/use-collapse-scroll-lock": {},
  "@/features/chat/mcp-apps/mcp-app-frame": {},
  "@/features/chat/mcp-apps/mcp-ui": {},
  "@/features/chat/mcp-sign-in-required": {},
  "@/features/connectors": {},
  "@/features/settings": {},
  "@/i18n": {},
  "@/components/assistant-ui/sandbox-files": {},
  "@/components/assistant-ui/sandbox-files-view": {},
  "@/features/chat/chat-project-scope": {},
  "@/features/chat/tool-approval": {},
  "@/lib/strip-ansi": {},
  "@/features/computer-use/summary": {},
  "@/lib/internet-icon": {},
  "@/lib/wrench-icon": {},
  "./tool-activity-open-state": {},
});

test("named card headers read the decision from their own part, including on reload", () => {
  for (const status of [{ type: "complete" } as const, undefined]) {
    for (const toolName of ["python", "terminal", "web_search", "mcp__server__read"]) {
      const header = () => renderToStaticMarkup(
        React.createElement(ToolFallbackTrigger, { toolName, status }),
      );
      part = { type: "tool-call", toolName, provenance: { approval_outcome: "denied" } };
      assert.match(header(), /Denied tool/, toolName);
      part = { type: "tool-call", toolName, result: "The user declined to run this tool call." };
      assert.match(header(), /Used tool/, toolName);
    }
  }
});

test("a search that never ran does not claim it searched", () => {
  const header = () => renderToStaticMarkup(
    React.createElement(ToolFallbackTrigger, {
      toolName: 'Searched "cats"',
      unapprovedName: "Web search · cats",
      status: { type: "complete" },
    }),
  );
  for (const outcome of ["denied", "expired", "unattended", "cancelled"]) {
    part = { type: "tool-call", toolName: "web_search", provenance: { approval_outcome: outcome } };
    assert.match(header(), /Web search · cats/);
    assert.doesNotMatch(header(), /Searched/);
  }
  part = { type: "tool-call", toolName: "web_search", result: "ok" };
  assert.match(header(), /Searched/);
});
