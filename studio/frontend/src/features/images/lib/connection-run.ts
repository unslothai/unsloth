// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { REMOTE_UNSLOTH_PROVIDER_TYPE } from "../../chat/provider-types.ts";

export interface ConnectionRun {
  model_kind?: string | null;
  provider_type?: string | null;
}

/** A provider's picture records no steps, guidance or seed; one from another computer running Unsloth does. */
export function isCloudRun(image: ConnectionRun): boolean {
  return image.model_kind === "connection" && image.provider_type !== REMOTE_UNSLOTH_PROVIDER_TYPE;
}
