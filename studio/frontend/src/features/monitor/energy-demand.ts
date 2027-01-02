// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect } from "react";

// Only reports need browser polling. The server sampler has its own lifecycle.
let views = 0;
const listeners = new Set<() => void>();

export function hasMeterView() {
  return views > 0;
}

export function observeMeterViews(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function retainMeterView() {
  if (++views === 1) {
    for (const listener of listeners) listener();
  }
  return () => {
    if (--views === 0) {
      for (const listener of listeners) listener();
    }
  };
}

export function useMeterView() {
  useEffect(retainMeterView, []);
}
