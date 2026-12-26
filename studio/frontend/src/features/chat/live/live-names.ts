// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Apart from live-text.ts, so tests load that without the translations.
import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import type { LiveNames } from "./live-text";

/** "Drawing" and "Page" in the app's language as it is now. */
export function liveNames(): LiveNames {
  return {
    drawing: translate("liveReplies.names.drawing"),
    page: translate("liveReplies.names.page"),
  };
}
