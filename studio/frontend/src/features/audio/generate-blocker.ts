// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface GenerateAction {
  label: string;
  onClick: () => void;
  primary?: boolean;
}

export interface GenerateBlocker {
  reason: string;
  actions?: GenerateAction[];
}
