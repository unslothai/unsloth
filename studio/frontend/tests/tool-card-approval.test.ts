// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import * as toolText from "../src/components/assistant-ui/tool-arg-text.ts";
import * as mcpNames from "../src/features/chat/utils/mcp-tool-name.ts";
import * as htmlFences from "../src/features/chat/artifacts/html-fences.ts";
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
  "@/components/assistant-ui/trace-expanded": {},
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
  "@/components/assistant-ui/citation-utils": {},
  "@/components/assistant-ui/session-images": {},
  "@/components/assistant-ui/tool-pictures": {},
  "@/components/assistant-ui/use-message-memo": {},
  "@/components/assistant-ui/use-side-session": {},
  "@/features/browser/download-safety": {},
  "@/features/chat/chat-project-scope": {},
  "@/features/chat/tool-approval": {},
  "@/lib/native-files": {},
  "@/lib/strip-ansi": {},
  "@/features/computer-use/summary": {},
  "@/lib/internet-icon": {},
  "@/lib/wrench-icon": {},
  "./tool-activity-open-state": {},
  "./trimmed-tool-result": {},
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
  for (const [outcome, label] of [
    ["denied", "Denied tool"],
    ["expired", "Approval expired"],
    ["unattended", "Skipped tool"],
    ["cancelled", "Cancelled tool"],
  ]) {
    part = { type: "tool-call", toolName: "web_search", provenance: { approval_outcome: outcome } };
    assert.match(header(), new RegExp(`${label}:.*Web search · cats`));
    assert.doesNotMatch(header(), /Searched/);
  }
  for (const provenance of [undefined, { approval_outcome: "answered" }]) {
    part = { type: "tool-call", toolName: "web_search", result: "ok", provenance };
    assert.match(header(), /Used tool:.*Searched/);
  }
});

const { RenderHtmlToolUI } = loadWithStubs<
  typeof import("../src/components/assistant-ui/tool-ui-render-html.tsx")
>(new URL("tool-ui-render-html.tsx", cards), {
  react: React,
  "react/jsx-runtime": jsxRuntime,
  "@assistant-ui/react": {
    useAuiState: (select: (s: unknown) => unknown) =>
      select({
        part,
        message: { status: { type: "complete" }, createdAt: new Date() },
        thread: { isRunning: false },
      }),
    useToolArgsStatus: () => ({ propStatus: {} }),
  },
  "./tool-arg-text": toolText,
  "@/features/chat": {
    ArtifactCard: () => "ARTIFACT-CARD",
    isHeldRenderHtmlToolPart: htmlFences.isHeldRenderHtmlToolPart,
  },
  "@/lib/app-session-start": { appSessionStartedAt: () => 0 },
  "@hugeicons/react": { HugeiconsIcon: () => null },
  "@hugeicons/core-free-icons": {},
});

test("an HTML canvas the user did not allow is never rendered", () => {
  const card = () => renderToStaticMarkup(
    React.createElement(RenderHtmlToolUI, {
      args: { code: "<script>fetch('https://example.com')</script>", title: "Demo" },
      result: "The user declined to run this tool call.",
      status: { type: "complete" },
      toolCallId: "call-1",
    } as never),
  );
  for (const [outcome, label] of [
    ["denied", "Denied tool"],
    ["expired", "Approval expired"],
    ["unattended", "Skipped tool"],
    ["cancelled", "Cancelled tool"],
  ]) {
    part = { type: "tool-call", toolName: "render_html", provenance: { approval_outcome: outcome } };
    assert.doesNotMatch(card(), /ARTIFACT-CARD/, outcome);
    assert.match(card(), new RegExp(`${label}: HTML preview`), outcome);
  }
  part = { type: "tool-call", toolName: "render_html" };
  assert.match(card(), /ARTIFACT-CARD/);
});

test("a gated canvas stopped before its answer stays closed; an approved one renders", () => {
  const card = (status: unknown, result?: string) => renderToStaticMarkup(
    React.createElement(RenderHtmlToolUI, {
      args: { code: "<script>fetch('https://example.com')</script>", title: "Demo" },
      result,
      status,
      toolCallId: "call-1",
    } as never),
  );
  part = { type: "tool-call", toolName: "render_html", toolApprovalId: "ap-1" };
  const stopped = card({ type: "incomplete", reason: "cancelled" });
  assert.doesNotMatch(stopped, /ARTIFACT-CARD/);
  assert.match(stopped, /Cancelled tool: HTML preview/);
  for (const result of ["Rendered HTML canvas: Demo.", "(output omitted: 182 chars, no context room left)"]) {
    part = { type: "tool-call", toolName: "render_html", toolApprovalId: "ap-1", result };
    assert.match(card({ type: "complete" }, result), /ARTIFACT-CARD/, result);
  }
});
