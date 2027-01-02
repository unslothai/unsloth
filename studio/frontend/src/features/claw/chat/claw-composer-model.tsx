// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { useClawThread } from "../claw-thread-context";
import { ClawModelPicker, useAgentModelPick } from "../pickers";
import { useClawStore } from "../store";
import { useClawSettings } from "../settings/use-claw-settings";

export function ClawComposerModel(): ReactElement | null {
  const thread = useClawThread();
  const scale = useUiSpaceScale();
  const { settings, save } = useClawSettings();
  const answering = useClawStore((state) => {
    const model = state.status?.running && state.status.model.loaded_instead ? state.status.model : null;
    return model?.name ? `${model.name}${model.variant ? `:${model.variant}` : ""}` : null;
  });
  const pick = useAgentModelPick(settings?.model ?? null, save);
  if (!thread?.current || !settings) return null;
  return (
    <div className="min-w-0" data-claw-composer-model="">
      <ClawModelPicker
        value={answering ?? settings.model}
        onChange={pick}
        inMessageBox={true}
        gapAbove={Math.round(17 * scale)}
      />
    </div>
  );
}
