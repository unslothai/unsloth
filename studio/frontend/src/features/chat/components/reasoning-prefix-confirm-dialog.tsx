// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useReasoningPrefixGuardStore } from "../lib/reasoning-prefix-guard";

export function ReasoningPrefixConfirmDialog() {
  const pending = useReasoningPrefixGuardStore((s) => s.pending);
  const close = () => useReasoningPrefixGuardStore.setState({ pending: null });

  return (
    <AlertDialog open={pending !== null} onOpenChange={(open) => !open && close()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Re-read the whole chat?</AlertDialogTitle>
          <AlertDialogDescription className="text-pretty leading-relaxed">
            This model writes the{" "}
            {pending?.subject === "effort" ? "reasoning effort" : "thinking setting"} at the start of
            its prompt, so the next reply
            has to process the chat again from the beginning (about{" "}
            {(pending?.tokens ?? 0).toLocaleString()} tokens) before it starts.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel variant="muted">Keep current setting</AlertDialogCancel>
          <AlertDialogAction
            onClick={() => {
              pending?.apply();
              close();
            }}
          >
            Change anyway
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
