// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type RefObject, useMemo, useRef } from "react";
import { modelConfigInstanceKey } from "../model-config/config-signature";
import {
  type ModelConfigHandoffRequest,
  modelConfigTarget,
} from "../model-config/model-config-handoff";
import { ModelConfigPage } from "./model-config-page";
import { ModelGenerationDefaults } from "./model-generation-defaults";

const SECTION_SCROLL_MARGIN = "scroll-mt-4";

function jumpTo(ref: RefObject<HTMLElement | null>) {
  ref.current?.scrollIntoView({ behavior: "smooth", block: "start" });
}

export function ModelDefaultsPanel({
  request,
  onBack,
  onRun,
}: {
  request: ModelConfigHandoffRequest;
  onBack: () => void;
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
  const generationRef = useRef<HTMLDivElement>(null);
  const loadRef = useRef<HTMLDivElement>(null);

  return (
    <div data-model-defaults="" className="flex flex-col pt-1">
      <div className="flex items-start gap-3 border-b border-border/60 pb-4">
        <div className="min-w-0 flex-1">
          <h2 className="text-ui-25 font-semibold leading-tight tracking-tight text-foreground">
            Model default configuration
          </h2>
          <p className="mt-1 truncate font-mono text-ui-12 text-muted-foreground">
            {quant ? `${name} · ${quant}` : name}
          </p>
          {/* The two sections are long; these skip the scroll between them. */}
          <nav aria-label="Sections" className="mt-3 flex flex-wrap gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => jumpTo(generationRef)}
            >
              Prompt and generation
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => jumpTo(loadRef)}
            >
              Load settings
            </Button>
          </nav>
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
      <div
        ref={generationRef}
        className={`border-b border-border/60 py-5 ${SECTION_SCROLL_MARGIN}`}
      >
        <ModelGenerationDefaults
          modelId={target.configId ?? target.id}
          checkpointIds={checkpointIds}
          variant={quant}
        />
      </div>
      <div ref={loadRef} className={`pt-5 ${SECTION_SCROLL_MARGIN}`}>
        <h3 className="text-ui-20 font-semibold leading-tight tracking-tight text-foreground">
          Load settings
        </h3>
        <p className="mt-1.5 text-ui-13 leading-snug text-muted-foreground">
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
