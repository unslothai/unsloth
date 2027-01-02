// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The model dropdown every Benchmarks tab shares. Picking means something different per tab,
// so the selection state stays with the caller.

import { ModelSelector } from "@/features/model-picker";
import type {
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import { cn } from "@/lib/utils";
import type { ReactElement } from "react";

export function BenchModelPicker({
  models,
  value,
  ggufVariant,
  loaded,
  locked,
  variant = "ghost",
  className,
  placeholder,
  onPick,
}: {
  models: ModelOption[];
  value?: string;
  ggufVariant?: string | null;
  /** Whether the pick is resident. Undefined lets ModelSelector treat any value as loaded. */
  loaded?: boolean;
  locked?: boolean;
  variant?: "outline" | "ghost" | "muted";
  className?: string;
  placeholder?: string;
  onPick: (id: string, meta: ModelSelectorChangeMeta) => void;
}): ReactElement {
  return (
    <div inert={locked} className={cn("min-w-0", locked && "pointer-events-none opacity-60")}>
      <ModelSelector
        key={locked ? "locked" : "enabled"}
        open={locked ? false : undefined}
        models={models}
        format="gguf"
        value={value ?? undefined}
        activeGgufVariant={ggufVariant ?? null}
        loaded={loaded}
        onValueChange={locked ? undefined : onPick}
        variant={variant}
        className={className}
        placeholder={placeholder}
      />
    </div>
  );
}
