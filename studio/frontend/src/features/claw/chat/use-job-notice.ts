// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAuiState } from "@assistant-ui/react";
import { useClawBubbles } from "../claw-thread-context";
import { isJobNotice } from "./job-notice";

export function useIsClawJobNotice(): boolean {
  const bubbles = useClawBubbles();
  return useAuiState(({ message }) => bubbles && isJobNotice(message));
}
