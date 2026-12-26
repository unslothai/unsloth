// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import type { LiveNames } from "./live-text";

export function liveNames(): LiveNames {
  return {
    drawing: translate("liveReplies.names.drawing"),
    page: translate("liveReplies.names.page"),
  };
}
