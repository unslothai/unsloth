// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type CustomReasoningLevels, MAX_LEVEL_VALUE } from "./custom-reasoning";
import { THINKING_LEVELS, type ThinkingLevel, thinkingLevelLabel } from "./thinking-levels";

// What a connection offers when its server lists no levels.
const STARTING_LEVELS: CustomReasoningLevels = { low: "low", medium: "medium", high: "high" };
const ADD_ORDER: readonly ThinkingLevel[] = ["xhigh", "max", "high", "medium", "low", "minimal"];

export function CustomReasoningLevelsField({
  levels,
  onChange,
}: {
  levels: CustomReasoningLevels | undefined;
  onChange: (levels: CustomReasoningLevels | undefined) => void;
}) {
  const rows = Object.entries(levels ?? {}) as [ThinkingLevel, string][];
  const next = ADD_ORDER.find((level) => levels?.[level] === undefined);
  const save = (entries: [ThinkingLevel, string][]) =>
    onChange(Object.fromEntries(entries));
  const replace = (index: number, row: [ThinkingLevel, string]) =>
    save(rows.map((current, i) => (i === index ? row : current)));

  return (
    <div className="flex flex-col gap-3 py-3">
      <div className="flex items-start justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-0.5">
          <div className="flex items-center gap-1.5">
            <Label htmlFor="provider-reasoning-levels" className="text-sm font-medium">
              Reasoning levels
            </Label>
            <InfoHint>
              Level is the name shown in the chat. API value is the text sent to the server for it.
              Applies to every model on this connection.
            </InfoHint>
          </div>
          <p id="provider-reasoning-levels-help" className="text-xs leading-snug text-muted-foreground">
            Choose the levels yourself. When off, the server's own list is used, or Low, Medium and
            High if it has none.
          </p>
        </div>
        <Switch
          className="mt-[var(--ui-title-cap-inset)]"
          id="provider-reasoning-levels"
          checked={levels !== undefined}
          onCheckedChange={(on) => onChange(on ? STARTING_LEVELS : undefined)}
          aria-describedby="provider-reasoning-levels-help"
        />
      </div>
      {levels ? (
        <div className="flex flex-col gap-2">
          <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_2rem] gap-2 text-xs text-muted-foreground">
            <span>Level</span>
            <span>API value</span>
          </div>
          {rows.map(([level, value], index) => (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: a row keeps its place when its level changes
              key={index}
              className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_2rem] items-center gap-2"
            >
              <Select
                value={level}
                onValueChange={(picked) =>
                  replace(index, [
                    picked as ThinkingLevel,
                    // A value nobody edited follows the level.
                    value === level ? picked : value,
                  ])
                }
              >
                <SelectTrigger className="h-9 w-full text-sm" aria-label={`Level ${index + 1}`}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {THINKING_LEVELS.map((option) => (
                    <SelectItem
                      key={option}
                      value={option}
                      disabled={option !== level && levels[option] !== undefined}
                    >
                      {thinkingLevelLabel(option)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Input
                className="h-9 text-sm"
                value={value}
                maxLength={MAX_LEVEL_VALUE}
                spellCheck={false}
                autoCapitalize="none"
                autoCorrect="off"
                aria-label={`API value for ${thinkingLevelLabel(level)}`}
                aria-invalid={value.trim() === ""}
                onChange={(event) => replace(index, [level, event.target.value])}
              />
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                className="size-8 text-muted-foreground"
                disabled={rows.length === 1}
                aria-label={`Remove ${thinkingLevelLabel(level)}`}
                onClick={() => save(rows.filter((_, i) => i !== index))}
              >
                <HugeiconsIcon icon={TrashIcon} className="size-4" />
              </Button>
            </div>
          ))}
          {next ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="w-fit"
              onClick={() => save([...rows, [next, next]])}
            >
              <HugeiconsIcon icon={PlusSignIcon} className="size-4" />
              Add level
            </Button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
