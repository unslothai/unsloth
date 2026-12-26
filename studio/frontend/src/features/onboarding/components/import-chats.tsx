// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { ImportSourceLogo } from "@/features/settings/components/import-source-logo";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { motion } from "motion/react";
import { LIGHT_CARD } from "../lib/card";
import { type ChatImport, IMPORT_APP_LABELS } from "../use-chat-import";

const MAX_CIRCLES = 4;

export function ImportChats({ state }: { state: ChatImport }) {
  const t = useT();
  const { apps, left, phase, problem, toggle, start } = state;
  if (apps.length === 0) return null;
  const chosen = apps.filter(({ source }) => !left.has(source));
  const chatCount = (count: number) =>
    count === 1
      ? t("settings.importExport.chatCountOne")
      : t("settings.importExport.chatCount", { count });
  const done = phase === "done" && !problem;
  const choosable = phase === "idle" && apps.length > 1;
  const total = chosen.reduce((sum, { chats }) => sum + chats, 0);
  const found = total > 0 || chosen.length === 0 ? [chatCount(total)] : [];
  if (chosen.length === 1) found.push(IMPORT_APP_LABELS[chosen[0].source]);
  const detail = done ? t("onboarding.import.doneBody") : found.join(" · ");

  const listed = chosen.length > 0 ? chosen : apps;
  const logos =
    listed.length > MAX_CIRCLES ? listed.slice(0, MAX_CIRCLES - 1) : listed;
  const circle =
    "bg-background ring-border flex size-10 items-center justify-center rounded-full ring-1";

  const summary = (
    <>
      <span
        aria-hidden={true}
        className={cn(
          "hidden shrink-0 -space-x-2 sm:flex",
          chosen.length === 0 && "opacity-50",
        )}
      >
        {logos.map(({ source }) => (
          <span key={source} className={circle}>
            <span className="scale-125">
              <ImportSourceLogo source={source} />
            </span>
          </span>
        ))}
        {listed.length > logos.length ? (
          <span
            className={cn(circle, "text-muted-foreground text-sm font-medium")}
          >
            +{listed.length - logos.length}
          </span>
        ) : null}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block text-base font-medium">
          {done
            ? t("onboarding.import.doneTitle")
            : t("onboarding.import.title")}
        </span>
        <span
          aria-live="polite"
          className={cn(
            "mt-0.5 flex items-center gap-1 text-sm",
            problem ? "text-destructive" : "text-foreground/75",
          )}
        >
          {problem ?? detail}
          {choosable ? (
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              className="size-3.5 shrink-0"
              strokeWidth={1.75}
            />
          ) : null}
        </span>
      </span>
    </>
  );
  const summaryClass =
    "flex min-w-0 flex-1 items-center gap-3.5 rounded-lg text-left";

  return (
    <motion.section
      aria-label={t("onboarding.import.title")}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.3 }}
      className={cn(
        "mx-auto mt-8 flex max-w-[calc(30rem*var(--ui-space-scale,1))] items-center gap-3 rounded-2xl px-4 py-4 dark:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:shadow-[var(--composer-shadow)]",
        LIGHT_CARD,
      )}
    >
      {choosable ? (
        <DropdownMenu>
          <DropdownMenuTrigger
            className={cn(
              summaryClass,
              "focus-visible:ring-ring cursor-pointer outline-none focus-visible:ring-2",
            )}
          >
            {summary}
          </DropdownMenuTrigger>
          <DropdownMenuContent
            data-pill-menu=""
            sideOffset={20}
            alignOffset={-16}
            className="w-[calc(30rem*var(--ui-space-scale,1))] bg-white p-1.5 dark:bg-popover data-[align=start]:ml-0"
            outside={
              <p className="text-muted-foreground px-3.5 pt-2 pb-2 text-xs leading-relaxed">
                {t("onboarding.import.body")}
              </p>
            }
          >
            {apps.map(({ source, chats }) => (
              <DropdownMenuCheckboxItem
                key={source}
                className="pl-3.5"
                checked={!left.has(source)}
                onCheckedChange={() => toggle(source)}
                onSelect={(event) => event.preventDefault()}
              >
                <ImportSourceLogo source={source} />
                <span className="flex-1">{IMPORT_APP_LABELS[source]}</span>
                {chats > 0 ? (
                  <span className="text-muted-foreground text-xs">
                    {chatCount(chats)}
                  </span>
                ) : null}
              </DropdownMenuCheckboxItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : (
        <div className={summaryClass}>{summary}</div>
      )}
      {done ? (
        <HugeiconsIcon
          icon={Tick02Icon}
          className="mr-2 size-6 shrink-0 text-emerald-600 dark:text-emerald-500"
          strokeWidth={2.5}
        />
      ) : phase === "done" ? null : (
        <Button
          type="button"
          variant="dark"
          size="lg"
          className="shrink-0 rounded-full px-5 font-medium"
          disabled={phase === "importing" || chosen.length === 0}
          onClick={start}
        >
          {phase === "importing" ? <Spinner className="size-3.5" /> : null}
          {phase === "importing"
            ? t("settings.chat.importingAction")
            : t("settings.chat.importChatsAction")}
        </Button>
      )}
    </motion.section>
  );
}
