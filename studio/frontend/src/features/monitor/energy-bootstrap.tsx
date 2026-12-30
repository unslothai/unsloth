// SPDX-License-Identifier: AGPL-3.0-only
import { lazy, Suspense } from "react";

const EnergyCollector = lazy(() =>
  import("./energy-collector").then(({ EnergyCollector }) => ({
    default: EnergyCollector,
  })),
);

// Start the compatibility probe as soon as the authenticated shell mounts.
// Only this background task waits for the meter code, never Settings or Monitor.
export function EnergyBootstrap() {
  return (
    <Suspense fallback={null}>
      <EnergyCollector />
    </Suspense>
  );
}
