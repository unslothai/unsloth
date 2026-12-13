// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useT } from "@/i18n";
import { Cancel01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { MAX_ASSISTANT_STARTERS, MAX_STARTER_CHARS } from "../../draft";

/** The prompts an assistant's new chat suggests above the composer. */
export function StartersEditor({ starters, onChange }: { starters: string[]; onChange: (starters: string[]) => void }) {
  const t = useT();
  return (
    <div className="flex flex-col gap-2" data-testid="starters-editor">
      {starters.map((starter, index) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: rows have no id, and a text key would remount the input per keystroke
        <div key={index} className="flex items-center gap-2">
          <Input
            value={starter}
            maxLength={MAX_STARTER_CHARS}
            placeholder={t("characters.assistants.starterPlaceholder")}
            aria-label={t("characters.assistants.starterLabel", { number: index + 1 })}
            onChange={(event) => onChange(starters.map((s, i) => (i === index ? event.target.value : s)))}
          />
          <Button
            variant="ghost"
            size="icon-sm"
            className="shrink-0 rounded-full text-muted-foreground"
            aria-label={t("characters.assistants.removeStarter")}
            onClick={() => onChange(starters.filter((_s, i) => i !== index))}
          >
            <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-icon" />
          </Button>
        </div>
      ))}
      {starters.length < MAX_ASSISTANT_STARTERS ? (
        <Button variant="ghost" size="sm" className="self-start" onClick={() => onChange([...starters, ""])}>
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
          {t("characters.assistants.addStarter")}
        </Button>
      ) : null}
    </div>
  );
}
