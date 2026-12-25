// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function ReloadPendingNote() {
  return (
    <p
      role="status"
      data-testid="media-reload-pending"
      className="w-full text-center text-ui-11 leading-snug text-muted-foreground"
    >
      Some settings you changed only apply after Reapply.
    </p>
  );
}
