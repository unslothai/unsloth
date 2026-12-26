// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import type { LearnedMemory } from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  type MemoryChat,
  loadChatMemory,
  turnMemoryOffForChat,
  turnMemoryOn,
} from "../utils/chat-memory-switch";

export function useChatMemorySwitch(
  { threadId, pairId }: MemoryChat,
  { temporary, refreshKey, onChange }: { temporary?: boolean; refreshKey?: string; onChange?: () => void } = {},
) {
  const t = useT();
  const incognito = useChatRuntimeStore((state) => state.incognito) || Boolean(temporary);
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const waitsOff = useChatRuntimeStore((state) => state.draftMemoryOff.includes(pairId ?? ""));
  const [loaded, setLoaded] = useState<LearnedMemory | null>(null);
  const [saving, setSaving] = useState(false);
  const [revision, setRevision] = useState(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: refreshKey, revision and waitsOff only read again
  useEffect(() => {
    if (incognito) return;
    let cancelled = false;
    void loadChatMemory({ threadId, pairId }, projectId)
      .then((result) => {
        if (!cancelled) setLoaded(result);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [threadId, pairId, projectId, incognito, refreshKey, revision, waitsOff]);
  // An unsent chat is sent with the store's choice, which its draft can bring back at any time.
  const memory = loaded && !threadId && !pairId ? { ...loaded, thread_enabled: !waitsOff } : loaded;
  const projectOff = memory?.project_mode === "off";
  const on = !incognito && !projectOff && Boolean(memory?.enabled && memory.thread_enabled);

  async function run(change: () => Promise<void>): Promise<void> {
    setSaving(true);
    try {
      await change();
    } catch (error) {
      toast.error(t("chatExtras.memoryMenu.changeFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
    }
    setSaving(false);
    setRevision((old) => old + 1);
    onChange?.();
  }

  const toggle = () =>
    void run(async () => {
      if (!memory) return;
      if (on) return turnMemoryOffForChat({ threadId, pairId });
      const undo = await turnMemoryOn({ threadId, pairId }, memory);
      if (undo)
        toast.success(t("chatExtras.memoryMenu.onEverywhere"), {
          action: { label: t("chatExtras.git.undo"), onClick: () => void run(undo) },
        });
    });

  return {
    on,
    loaded: memory !== null,
    offHere: Boolean(memory?.enabled && !memory.thread_enabled),
    projectOff,
    incognito,
    disabled: incognito || !memory || projectOff || saving,
    toggle,
  };
}
