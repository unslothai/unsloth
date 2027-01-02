// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";
import { ClawEventsMount } from "./claw-events-mount";
import { ClawNotifier } from "./claw-notifier";

export default function ClawBackground(): ReactElement {
  return (
    <>
      <ClawEventsMount />
      <ClawNotifier />
    </>
  );
}
