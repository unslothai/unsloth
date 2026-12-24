// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { type StudioDevice, getStudioDevice } from "../api/chat-api";

let deviceRequest: Promise<StudioDevice> | null = null;

export function useStudioDevice(): StudioDevice | null {
  const [device, setDevice] = useState<StudioDevice | null>(null);
  useEffect(() => {
    let live = true;
    deviceRequest ??= getStudioDevice().catch((error) => {
      deviceRequest = null;
      throw error;
    });
    deviceRequest.then(
      (value) => {
        if (live) setDevice(value);
      },
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, []);
  return device;
}
