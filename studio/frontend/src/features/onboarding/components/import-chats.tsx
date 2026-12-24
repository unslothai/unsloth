// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { EXTERNAL_IMPORT_LABELS } from "@/features/settings/api/external-import";
import { ImportSourceLogo } from "@/features/settings/components/import-source-logo";
import { useT } from "@/i18n";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { motion } from "motion/react";
import type { ChatImport } from "../use-chat-import";

export function ImportChats({ state }: { state: ChatImport }) {
  const t = useT();
  const { apps, left, phase, problem, toggle, start } = state;
  if (apps.length === 0) return null;
  const busy = phase === "importing";
  return (
    <motion.section
      aria-label={t("onboarding.import.title")}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.3 }}
      className="bg-muted/40 mt-8 rounded-2xl px-5 py-4"
    >
      <div className="flex items-center gap-4">
        <div className="min-w-0 flex-1">
          <div className="text-[0.9375rem] font-semibold">
            {t("onboarding.import.title")}
          </div>
          <div
            aria-live="polite"
            className={cn(
              "mt-0.5 text-xs leading-relaxed",
              problem ? "text-destructive" : "text-muted-foreground",
            )}
          >
            {problem ??
              (phase === "done"
                ? t("onboarding.import.done")
                : t("onboarding.import.body"))}
          </div>
        </div>
        {phase === "done" ? (
          problem ? null : (
            <HugeiconsIcon
              icon={Tick02Icon}
              className="size-5 shrink-0 text-emerald-600 dark:text-emerald-500"
              strokeWidth={2.5}
            />
          )
        ) : (
          <Button
            type="button"
            variant="dark"
            className="h-9 shrink-0 rounded-full px-4 text-sm font-semibold"
            disabled={busy || left.size === apps.length}
            onClick={start}
          >
            {busy ? <Spinner className="size-3.5" /> : null}
            {busy
              ? t("settings.chat.importingAction")
              : t("settings.chat.importChatsAction")}
          </Button>
        )}
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {apps.map(({ source, chats }) => {
          const on = !left.has(source);
          return (
            <button
              key={source}
              type="button"
              aria-pressed={on}
              disabled={phase !== "idle"}
              onClick={() => toggle(source)}
              className={cn(
                "bg-background ring-border focus-visible:ring-ring flex h-8 items-center gap-1.5 rounded-full pr-3 pl-2 text-xs ring-1 transition-opacity outline-none focus-visible:ring-2",
                on
                  ? "enabled:hover:ring-ring"
                  : "opacity-50 enabled:hover:opacity-80",
              )}
            >
              <ImportSourceLogo source={source} />
              <span className="font-medium">
                {EXTERNAL_IMPORT_LABELS[source]}
              </span>
              <span className="text-muted-foreground">
                {chats === 1
                  ? t("settings.importExport.chatCountOne")
                  : t("settings.importExport.chatCount", { count: chats })}
              </span>
              {on ? (
                <HugeiconsIcon
                  icon={Tick02Icon}
                  className="size-3.5 text-emerald-600 dark:text-emerald-500"
                  strokeWidth={2.5}
                />
              ) : null}
            </button>
          );
        })}
      </div>
    </motion.section>
  );
}
