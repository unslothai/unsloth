// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useMemo } from "react";
import { modelConfigInstanceKey } from "../model-config/config-signature";
import {
  type ModelConfigHandoffRequest,
  modelConfigTarget,
} from "../model-config/model-config-handoff";
import { ModelConfigPage } from "./model-config-page";

/** A model's (or quant's) saved Run settings, edited without loading it (the Hub's gear). */
export function ModelDefaultsPanel({
  request,
  onBack,
  onRun,
}: {
  request: ModelConfigHandoffRequest;
  onBack: () => void;
  /** Only the engine picker's Use reaches this: Save is the panel's own action. */
  onRun: () => void;
}) {
  const target = useMemo(
    () => modelConfigTarget(request.id, request.meta, request.displayName),
    [request],
  );
  const quant = target.ggufVariant;
  const name = request.displayName?.trim() || target.displayName;

  return (
    <div data-model-defaults="" className="flex flex-col pt-1">
      <div className="flex items-start gap-3 border-b border-border/60 pb-4">
        <div className="min-w-0 flex-1">
          <h2 className="text-ui-17 font-semibold leading-tight text-foreground">
            Model default configuration
          </h2>
          <p className="mt-1 truncate font-mono text-ui-12 text-muted-foreground">
            {quant ? `${name} · ${quant}` : name}
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="shrink-0 gap-1.5"
          onClick={onBack}
        >
          <HugeiconsIcon
            icon={ChevronLeftStandardIcon}
            strokeWidth={1.75}
            className="size-3.5"
          />
          Back to model
        </Button>
      </div>
      <p className="pt-3 text-ui-12 leading-snug text-muted-foreground">
        Saved settings apply every time this {quant ? "quantization" : "model"}{" "}
        loads.
      </p>
      <div className="model-defaults-config pt-5">
        <ModelConfigPage
          key={modelConfigInstanceKey(
            target.configId ?? target.id,
            target.ggufVariant,
            null,
          )}
          target={target}
          onRun={() => onRun()}
          showHeader={false}
          saveOnly={true}
        />
      </div>
    </div>
  );
}
