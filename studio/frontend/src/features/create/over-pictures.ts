// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";

const MARK = "data-over-pictures";

/** On the page, not a panel: menus open outside it. create.css thickens their glass by this. */
export function useOverPictures(active: boolean): void {
  useEffect(() => {
    if (!active) return;
    const owner = Symbol();
    owners.add(owner);
    document.documentElement.setAttribute(MARK, "");
    return () => {
      owners.delete(owner);
      if (owners.size === 0) document.documentElement.removeAttribute(MARK);
    };
  }, [active]);
}

// Moving between pages can show the next before the last one hides.
const owners = new Set<symbol>();
