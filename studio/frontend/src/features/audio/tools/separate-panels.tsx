// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PanelSwitch } from "@/features/create";
import { type OverlapValue, roformerOverlapLogic } from "../separate-policy";
import type { AudioToolPanel } from "./types";

export const roformerOverlapPanel: AudioToolPanel<OverlapValue> = {
  ...roformerOverlapLogic,
  Component: ({ value, onChange, disabled }) => (
    <PanelSwitch
      label="Go over it twice"
      hint="Cleaner parts, and about three times slower. Changing it reloads the model, which takes a few seconds."
      checked={value.overlap}
      disabled={disabled}
      onChange={(overlap) => onChange({ overlap })}
    />
  ),
};

export const SEPARATE_TOOL_PANELS = [roformerOverlapPanel] as const;
