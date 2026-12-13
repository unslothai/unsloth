// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import type { ModelThinking } from "../thinking-levels";

const QUANT_SUFFIX = /:[^/:]+$/;

/** Under a thinking picker: which levels are listed, and what a model without the chosen one does. */
export function ThinkingNote({
  thinking,
  model,
  className,
}: {
  /** null: the model is not loaded, so every level is listed. */
  thinking: ModelThinking | null;
  /** The model's id; shown without its path or quant ("org/Qwen3-8B-GGUF:Q4_K_M" reads "Qwen3-8B-GGUF"). */
  model: string;
  className?: string;
}) {
  const t = useT();
  const plain = model.trim().replace(QUANT_SUFFIX, "");
  model = plain.slice(plain.lastIndexOf("/") + 1) || plain;
  let text: string;
  if (thinking === null) text = t("thinkingLevels.notLoaded");
  else if (thinking.thinks) {
    text = t(
      thinking.levels.length > 0
        ? "thinkingLevels.levels"
        : "thinkingLevels.onOff",
      { model },
    );
    if (!thinking.canTurnOff)
      text += ` ${t("thinkingLevels.alwaysOn", { model })}`;
  } else text = t("thinkingLevels.noThinking", { model });
  return (
    <p className={className ?? "text-ui-13 text-muted-foreground"}>{text}</p>
  );
}
