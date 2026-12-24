// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, isValidElement } from "react";
import { shallow } from "zustand/shallow";

type RoundProps = { startIndex: number; endIndex: number; children?: ReactNode };

function samePart(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (!isValidElement<Record<string, unknown>>(a) || !isValidElement<Record<string, unknown>>(b)) return false;
  if (a.type !== b.type || a.key !== b.key) return false;
  const keys = Object.keys(b.props);
  return (
    keys.length === Object.keys(a.props).length &&
    keys.every((key) => key !== "children" && (Object.is(a.props[key], b.props[key]) || shallow(a.props[key], b.props[key])))
  );
}

/** assistant-ui hands every round new, equal children whenever the reply gains a part. */
export function sameRound(prev: RoundProps, next: RoundProps): boolean {
  if (prev.startIndex !== next.startIndex || prev.endIndex !== next.endIndex) return false;
  const [a, b] = [prev.children, next.children];
  if (!Array.isArray(a) || !Array.isArray(b)) return samePart(a, b);
  return a.length === b.length && b.every((part, at) => samePart(a[at], part));
}
