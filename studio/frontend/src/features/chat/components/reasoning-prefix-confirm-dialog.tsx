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
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";
import { useEffect } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { reasoningScope, useReasoningPrefixGuardStore } from "../lib/reasoning-prefix-guard";

export function ReasoningPrefixConfirmDialog() {
  const t = useT();
  const pending = useReasoningPrefixGuardStore((s) => s.pending);
  const tokens = (pending?.tokens ?? 0).toLocaleString();
  const scope = useChatRuntimeStore(reasoningScope);
  const close = () => useReasoningPrefixGuardStore.setState({ pending: null });
  const stale = pending !== null && pending.origin !== scope;
  useEffect(() => {
    if (stale) useReasoningPrefixGuardStore.setState({ pending: null });
  }, [stale]);

  return (
    <AlertDialog open={pending !== null && !stale} onOpenChange={(open) => !open && close()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("chatPage.reasoningPrefix.title")}</AlertDialogTitle>
          <AlertDialogDescription className="text-pretty leading-relaxed">
            {pending?.subject === "effort"
              ? t("chatPage.reasoningPrefix.effortBody", { tokens })
              : t("chatPage.reasoningPrefix.thinkingBody", { tokens })}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel variant="muted">
            {t("chatPage.reasoningPrefix.keep")}
          </AlertDialogCancel>
          <AlertDialogAction
            onClick={() => {
              pending?.apply();
              close();
            }}
          >
            {t("chatPage.reasoningPrefix.change")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
