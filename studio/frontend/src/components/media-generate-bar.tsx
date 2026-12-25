// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Unpainted: the scrolling column's mask provides the fade, which avoids dark-mode banding. */
export const MEDIA_GENERATE_BAR_CLASS =
  "relative z-10 flex shrink-0 flex-wrap items-center justify-center gap-x-2 gap-y-2.5 px-4 pt-2 pb-4 @max-[50rem]:sticky @max-[50rem]:bottom-0 @max-[50rem]:z-20 @max-[50rem]:border-t @max-[50rem]:border-border/60 @max-[50rem]:bg-background @max-[50rem]:pt-3 @max-[50rem]:pb-[max(0.75rem,env(safe-area-inset-bottom))]";

export const MEDIA_ACTION_BUTTON = "relative z-10 h-9 px-4 py-0 text-ui-13";

export const MEDIA_GO_BUTTON =
  "relative z-10 h-9 min-w-28 px-6 py-0 text-ui-13 bg-control-accent text-control-accent-foreground hover:bg-control-accent/85 disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100";

export const MEDIA_STOP_BUTTON = `${MEDIA_ACTION_BUTTON} hover:bg-muted dark:hover:bg-muted`;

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
