// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useMemo, useState } from "react";

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import { ParamSlider } from "@/features/chat";
import type { DiffusionLoraInfo, LoraSpecInput } from "@/features/images/api";
import { LoraAddMenu } from "@/features/images/lora-add-menu";
import { TrashIcon } from "@/lib/hugeicons-derived";

import { MAX_VIDEO_LORAS } from "./video-lora";

/** LoRAs merge at model load, so rows are a pending selection. */
export function VideoLoraField({
  catalog,
  selection,
  onSelectionChange,
  baked,
  reloadNeeded,
  strengthOnly = false,
  suggested,
  mayStay = false,
  reloadDisabled,
  onReload,
}: {
  catalog: readonly DiffusionLoraInfo[];
  selection: LoraSpecInput[];
  onSelectionChange: (next: LoraSpecInput[]) => void;
  baked: readonly string[];
  reloadNeeded: boolean;
  strengthOnly?: boolean;
  suggested?: string | null;
  mayStay?: boolean;
  reloadDisabled: boolean;
  onReload: () => void;
}) {
  const [focusRow, setFocusRow] = useState<number | null>(null);
  const sorted = useMemo(
    () => [...catalog].sort((a, b) => Number(Boolean(b.fine_tuned)) - Number(Boolean(a.fine_tuned))),
    [catalog],
  );
  const taken = useMemo(() => new Set(selection.map((l) => l.id.trim())), [selection]);
  const update = (i: number, patch: Partial<LoraSpecInput>) =>
    onSelectionChange(selection.map((p, j) => (j === i ? { ...p, ...patch } : p)));

  return (
    <div className="flex flex-col gap-1.5" data-testid="video-loras">
      <div className="flex items-center gap-1">
        <span className="text-xs font-medium text-muted-foreground">LoRAs</span>
        <InfoHint>
          Adapters trained for this model. Most models merge them into their weights when they load,
          so a change loads the model again; MiniMax-H3 can often keep the model. 1.0 is the full
          effect, 0 leaves it out.
        </InfoHint>
      </div>
      <div className="space-y-2">
        {sorted.length > 0 && (
          <datalist id="video-lora-suggestions">
            {sorted.map((a) => (
              <option key={a.id} value={a.id}>
                {a.fine_tuned ? `${a.display_name} (fine-tuned)` : a.display_name}
              </option>
            ))}
          </datalist>
        )}
        {selection.map((sel, i) => (
          <div
            // Index key: sel.id is editable, so keying on it drops focus.
            // biome-ignore lint/suspicious/noArrayIndexKey: the row position is its identity while editing
            key={i}
            className="space-y-1.5 rounded-lg border border-border bg-muted/30 p-2"
          >
            <div className="flex items-center gap-2">
              <Input
                value={sel.id}
                autoFocus={i === focusRow}
                onFocus={i === focusRow ? () => setFocusRow(null) : undefined}
                list={sorted.length > 0 ? "video-lora-suggestions" : undefined}
                placeholder="LoRA id"
                aria-label={`LoRA ${i + 1}`}
                spellCheck={false}
                autoCapitalize="none"
                autoCorrect="off"
                className="h-8 flex-1 text-xs"
                onChange={(e) => update(i, { id: e.target.value })}
              />
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-8 shrink-0"
                aria-label={`Remove LoRA ${i + 1}`}
                onClick={() => onSelectionChange(selection.filter((_, j) => j !== i))}
              >
                <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
              </Button>
            </div>
            <ParamSlider
              inline={true}
              label="Weight"
              value={sel.weight}
              min={0}
              max={2}
              step={0.05}
              onChange={(v) => update(i, { weight: v })}
            />
          </div>
        ))}
        {suggested && selection.length === 0 && (
          <div
            className="flex items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground"
            data-testid="video-suggested-lora"
          >
            <span>
              With Lightricks' distilled LoRA, this full model draws a clip 2 to 4 times as fast (16
              instead of 65 minutes at 1280x704 on a Ryzen AI Max). It is an 8.9 GB download, takes up
              to as much memory, and you accept its terms on Hugging Face first.
            </span>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              className="shrink-0 text-xs"
              onClick={() => onSelectionChange([{ id: suggested, weight: 1 }])}
            >
              Add it
            </Button>
          </div>
        )}
        {selection.length < MAX_VIDEO_LORAS && (
          <div className="flex gap-2">
            <LoraAddMenu
              catalog={sorted}
              takenIds={taken}
              onAdd={(spec, focus) => {
                setFocusRow(focus ? selection.length : null);
                onSelectionChange([...selection, spec]);
              }}
            />
          </div>
        )}
        {baked.length > 0 && (
          <p className="text-ui-11 leading-snug text-muted-foreground [overflow-wrap:anywhere]" data-testid="video-baked-loras">
            Baked into the loaded model: {baked.join(", ")}
          </p>
        )}
        {reloadNeeded && (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-dashed px-3 py-2 text-xs text-muted-foreground">
            <span>
              {strengthOnly
                ? "This change is not applied yet. The model stays loaded."
                : mayStay
                  ? "This change is not applied yet. The model stays loaded if these LoRAs fit, and loads again if not."
                  : "LoRAs are merged at load. Reload to apply this selection."}
            </span>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              className="shrink-0 text-xs"
              disabled={reloadDisabled}
              onClick={onReload}
            >
              <HugeiconsIcon icon={Refresh01Icon} className="size-3.5" />
              {strengthOnly || mayStay ? "Apply" : "Reload to apply"}
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}
