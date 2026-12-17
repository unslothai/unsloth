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
import { ModelGenerationDefaults } from "./model-generation-defaults";

export function ModelDefaultsPanel({
  request,
  onBack,
  onRun,
}: {
  request: ModelConfigHandoffRequest;
  onBack: () => void;
  /** Only the engine picker's Use calls this. */
  onRun: () => void;
}) {
  const target = useMemo(
    () => modelConfigTarget(request.id, request.meta, request.displayName),
    [request],
  );
  const checkpointIds = useMemo(
    () => [...new Set([target.configId ?? target.id, target.id])],
    [target],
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
      <div className="border-b border-border/60 py-5">
        <ModelGenerationDefaults
          modelId={target.configId ?? target.id}
          checkpointIds={checkpointIds}
        />
      </div>
      <div className="pt-5">
        <h3 className="text-ui-14 font-semibold text-foreground">
          Load settings
        </h3>
        <p className="mt-1 text-ui-12 leading-snug text-muted-foreground">
          Saved for this {quant ? "quantization" : "model"} and used every time
          it loads.
        </p>
      </div>
      <div className="model-defaults-config pt-4">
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
          focusField="advanced"
        />
      </div>
    </div>
  );
}
