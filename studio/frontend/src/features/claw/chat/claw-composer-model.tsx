// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, type ReactNode, useCallback } from "react";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { useClawThread } from "../claw-thread-context";
import { ClawModelPicker, ClawPickerFoot } from "../pickers";
import { useClawSettings } from "../settings/use-claw-settings";

export function ClawComposerModel(): ReactElement | null {
  const thread = useClawThread();
  const scale = useUiSpaceScale();
  const { settings, save } = useClawSettings();
  const model = settings?.model ?? null;
  const foot = useCallback(
    (close: () => void): ReactNode => (
      <ClawPickerFoot model={model} onReset={() => void save({ model: null })} close={close} />
    ),
    [model, save],
  );
  if (!thread?.current || !settings) return null;
  return (
    <div className="min-w-0" data-claw-composer-model="">
      <ClawModelPicker
        value={settings.model}
        onChange={(model) => void save({ model })}
        // Clears the one-row composer's edge by the + menu's gap.
        foot={foot}
        gapAbove={Math.round(17 * scale)}
      />
    </div>
  );
}
