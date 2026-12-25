// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type FunctionComponent, memo, useInsertionEffect, useRef, useState } from "react";

/** memo() for a control whose owner makes its callbacks anew on every render, as a page that renders on every
 *  key does: the props named in `callbacks` always call the owner's newest one, and only a change in another
 *  prop redraws it. Name only callbacks that events call, never one whose result is drawn. */
export function steady<P extends object>(
  Control: FunctionComponent<P>,
  callbacks: readonly (keyof P)[],
): FunctionComponent<P> {
  const Drawn = memo(Control) as unknown as FunctionComponent<P>;
  function Steady(props: P) {
    const newest = useRef(props);
    // Before any layout effect, so nothing that runs in this commit reads the owner's previous render.
    useInsertionEffect(() => {
      newest.current = props;
    });
    const [held] = useState(() => {
      const calls: Partial<P> = {};
      for (const name of callbacks) {
        calls[name] = ((...args: unknown[]) =>
          (newest.current[name] as ((...args: unknown[]) => unknown) | undefined)?.(...args)) as P[typeof name];
      }
      return calls;
    });
    const drawn = { ...props };
    for (const name of callbacks) if (props[name]) drawn[name] = held[name] as P[typeof name];
    return <Drawn {...drawn} />;
  }
  Steady.displayName = `Steady(${Control.displayName ?? Control.name})`;
  return Steady;
}
