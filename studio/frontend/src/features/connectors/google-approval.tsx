// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createRoot } from "react-dom/client";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { translate } from "@/i18n";

interface GooglePreview {
  app: string;
  tool: string;
  question: string;
  message: string;
}

type Decision = "allow" | "deny" | "dismiss";

function renderApproval(preview: GooglePreview, answer: (decision: Decision) => void) {
  return (
    <AlertDialog open onOpenChange={(open) => { if (!open) answer("dismiss"); }}>
      <AlertDialogContent className="max-h-[85dvh] grid-rows-[auto_minmax(0,1fr)_auto]">
        <AlertDialogTitle className="break-all">
          {preview.app} · {preview.tool}
        </AlertDialogTitle>
        <AlertDialogDescription asChild>
          {/* Treat all provider text as data. A preview must never load inline images or links. */}
          <div className="overflow-y-auto whitespace-pre-wrap break-words">
            {preview.question && preview.message !== preview.question && (
              <p className="mb-3 font-medium text-foreground">{preview.question}</p>
            )}
            {preview.message}
          </div>
        </AlertDialogDescription>
        <AlertDialogFooter>
          <AlertDialogCancel onClick={() => answer("deny")}>
            {translate("browser.agent.deny")}
          </AlertDialogCancel>
          <AlertDialogAction onClick={() => answer("allow")}>
            {translate("settings.connectors.allowOnce")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

// Only opaque IDs pass through the stream. Replayed events cannot supply their own
// preview or request a remembered decision. A stopped call unmounts immediately.
export async function reviewGoogleAction(
  id: string,
  sessionId: string,
  signal: AbortSignal,
  epoch: number,
): Promise<void> {
  const current = () => !signal.aborted && getAuthSessionEpoch() === epoch;
  if (!current() || !/^[\w-]{22}$/.test(id)) return;
  const path = `/api/mcp/servers/connectors/google-approval/${id}`;
  const response = await authFetch(`${path}?session_id=${encodeURIComponent(sessionId)}`, { signal });
  if (response.status === 404 || !current()) return;
  if (!response.ok) throw new Error("Could not retrieve Google approval");
  const preview: GooglePreview = await response.json();
  if (!current()) return;
  const root = createRoot(document.createElement("div"));
  const decision = await new Promise<Decision>((resolve) => {
    const cancel = () => resolve("dismiss");
    signal.addEventListener("abort", cancel, { once: true });
    root.render(renderApproval(preview, (answer) => {
      signal.removeEventListener("abort", cancel);
      resolve(answer);
    }));
  }).finally(() => root.unmount());
  if (!current()) return;
  const result = await authFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, decision }),
    signal,
  });
  if (!result.ok && result.status !== 404) throw new Error("Could not answer Google approval");
}
