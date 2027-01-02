// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { MAX_ALTERNATE_GREETINGS } from "../../draft";
import { EditorCard } from "./editor-section";

export function GreetingsEditor({
  firstMes,
  alternates,
  onFirstMes,
  onAlternates,
  assistant = false,
}: {
  firstMes: string;
  alternates: string[];
  onFirstMes: (text: string) => void;
  onAlternates: (alternates: string[]) => void;
  assistant?: boolean;
}) {
  const t = useT();
  const label = assistant ? t("characters.assistants.opening") : t("characters.editor.greetings");
  const [current, setCurrent] = useState(0);
  const greetings = [firstMes, ...alternates];
  const opening = greetings.findIndex((text) => text.trim());
  const greetingName = (index: number) =>
    index === 0 ? t("characters.editor.mainGreeting") : t("characters.editor.alternateGreeting", { number: index });

  function setText(index: number, text: string) {
    if (index === 0) onFirstMes(text);
    else onAlternates(alternates.map((g, i) => (i === index - 1 ? text : g)));
  }

  return (
    <EditorCard>
      <div className="flex flex-col gap-1">
        <h2 className="text-ui-15 font-semibold text-foreground">{label}</h2>
        <p className="text-ui-13 text-muted-foreground">
          {alternates.some((text) => text.trim())
            ? t("characters.editor.greetingsOpenWith", { greeting: greetingName(opening) })
            : assistant ? t("characters.assistants.openingHint") : t("characters.editor.greetingsHint")}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label={label}>
        {greetings.map((_, index) => (
          <button
            key={index}
            type="button"
            role="tab"
            aria-selected={current === index}
            onClick={() => setCurrent(index)}
            className={cn(
              "h-8 cursor-pointer rounded-full px-3.5 text-ui-13 font-medium transition-colors",
              current === index ? "bg-foreground text-background" : "bg-muted text-muted-foreground hover:text-foreground dark:bg-card",
            )}
          >
            {greetingName(index)}
          </button>
        ))}
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="rounded-full"
          disabled={alternates.length >= MAX_ALTERNATE_GREETINGS}
          onClick={() => {
            onAlternates([...alternates, ""]);
            setCurrent(greetings.length);
          }}
        >
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
          {t("characters.editor.addGreeting")}
        </Button>
      </div>
      <div className="relative">
        <Textarea
          value={greetings[current] ?? ""}
          placeholder={assistant ? t("characters.assistants.openingPlaceholder") : t("characters.editor.greetingPlaceholder")}
          aria-label={label}
          className={cn("max-h-[55vh] font-sans text-ui-15 leading-relaxed", assistant ? "min-h-20" : "min-h-36")}
          onChange={(event) => setText(current, event.target.value)}
        />
        {current > 0 ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="mt-2"
            onClick={() => {
              onAlternates(alternates.filter((_, i) => i !== current - 1));
              setCurrent(Math.max(0, current - 1));
            }}
          >
            {t("characters.editor.removeGreeting")}
          </Button>
        ) : null}
      </div>
    </EditorCard>
  );
}
