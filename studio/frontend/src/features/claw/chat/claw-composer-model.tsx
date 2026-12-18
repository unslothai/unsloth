// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";
import { useClawThread } from "../claw-thread-context";
import { ClawModelPicker } from "../pickers";
import { useClawSettings } from "../settings/use-claw-settings";

/** Claw's model, chosen where Chat chooses its own: on the composer's bottom row. */
export function ClawComposerModel(): ReactElement | null {
  const thread = useClawThread();
  const { settings, save } = useClawSettings();
  if (!thread?.current || !settings) return null;
  return (
    <div className="min-w-0" data-claw-composer-model="">
      <ClawModelPicker value={settings.model} onChange={(model) => void save({ model })} />
    </div>
  );
}
