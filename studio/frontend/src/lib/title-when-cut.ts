// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MouseEvent } from "react";

/** onMouseEnter for a row: its full text as a tooltip, only while its `.truncate` text is cut short. */
export function titleWhenCut(text: string) {
  return ({ currentTarget }: MouseEvent<HTMLElement>): void => {
    const label = currentTarget.querySelector(".truncate");
    if (label && label.scrollWidth > label.clientWidth)
      currentTarget.title = text;
    else currentTarget.removeAttribute("title");
  };
}
