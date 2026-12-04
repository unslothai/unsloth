// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import { SettingsRow } from "./settings-row";

// The list lives on Remote & LAN, beside the other ways of reaching Unsloth. English like that section.
// Only the desktop backend refuses other origins; a web launch admits them all and hides the list.
export function CorsOriginsLink() {
  if (!isTauri) return null;
  return (
    <SettingsRow
      label="Browser access (CORS)"
      description="Let a web app on another address, like Open WebUI or your own page, call Unsloth from the browser. Allow its address in Remote & LAN."
    >
      <button
        type="button"
        onClick={() =>
          useSettingsDialogStore
            .getState()
            .openDialog("remote-lan", { scrollTarget: "remote-lan-cors" })
        }
        className="inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-ui-11 font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        Open in Remote &amp; LAN
        <HugeiconsIcon icon={ChevronRightStandardIcon} className="size-3" />
      </button>
    </SettingsRow>
  );
}
