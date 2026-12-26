// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type FunctionComponent, memo, useInsertionEffect, useRef, useState } from "react";

/** memo() that ignores new identities of the named `callbacks` and always calls the newest.
 *  Name only callbacks that events or effects call, never one whose result is drawn. */
export function steady<P extends object>(
  Control: FunctionComponent<P>,
  callbacks: readonly (keyof P)[],
): FunctionComponent<P> {
  const Drawn = memo(Control) as unknown as FunctionComponent<P>;
  function Steady(props: P) {
    const newest = useRef(props);
    // Insertion, not layout: a child's layout effect may already call one.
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
