// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";

const ID = "slower-notice";
const closed = new Set<string>();

/** A closed hint stays away for later loads. */
export function showSlowerNotice(
  title: string,
  {
    slower_notice: notice,
    slower_command: command,
  }: { slower_notice?: string | null; slower_command?: string | null },
): void {
  if (!notice || closed.has(notice)) return;
  toast.warning(title, {
    id: ID,
    description: notice,
    duration: 30_000,
    onDismiss: () => closed.add(notice),
    action: command
      ? {
          label: translate("sandboxSetup.copyCommand"),
          onClick: async (event) => {
            event.preventDefault();
            if (await copyToClipboard(command)) {
              toast.dismiss(ID);
              toast.success(translate("sandboxSetup.copied"));
            } else toast.error(translate("sandboxSetup.copyFailed"));
          },
        }
      : undefined,
  });
}
