// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Replaces react-remove-scroll, whose document listeners make WebKit restyle the whole page. */

import { forwardRef, type ReactElement, useEffect } from "react";
import type { IRemoveScrollProps } from "react-remove-scroll/dist/es2015/types";
import { RemoveScroll as RemoveScrollUI } from "react-remove-scroll/UI";

const LOCK_ATTRIBUTE = "data-scroll-locked";

function lockCount(): number {
  const count = Number.parseInt(document.body.getAttribute(LOCK_ATTRIBUTE) || "0", 10);
  return Number.isFinite(count) ? count : 0;
}

function ScrollLockSideCar({ removeScrollBar }: { removeScrollBar?: boolean }): ReactElement | null {
  useEffect(() => {
    if (removeScrollBar === false) return;
    document.body.setAttribute(LOCK_ATTRIBUTE, String(lockCount() + 1));
    return () => {
      const next = lockCount() - 1;
      if (next <= 0) document.body.removeAttribute(LOCK_ATTRIBUTE);
      else document.body.setAttribute(LOCK_ATTRIBUTE, String(next));
    };
  }, [removeScrollBar]);
  return null;
}

// React 19 ignores defaultProps and Radix passes none; without these defaults the lock never engages.
const RemoveScrollLock = forwardRef<HTMLElement, IRemoveScrollProps>(function RemoveScroll(
  { enabled = true, removeScrollBar = true, inert = false, ...props },
  ref,
) {
  return (
    <RemoveScrollUI
      {...props}
      enabled={enabled}
      removeScrollBar={removeScrollBar}
      inert={inert}
      ref={ref}
      sideCar={ScrollLockSideCar}
    />
  );
});

export const RemoveScroll = Object.assign(RemoveScrollLock, {
  classNames: RemoveScrollUI.classNames,
});

export default RemoveScroll;
