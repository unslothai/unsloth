// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* Upstream's resource fibers with their arrays cut to size: V8 gives a first push 17 slots, and each fiber lives as long as its message. */

import { renderResourceFiber as upstreamRender } from "../../node_modules/@assistant-ui/tap/dist/core/ResourceFiber.js";

export {
  commitResourceFiber,
  createResourceFiber,
  unmountResourceFiber,
} from "../../node_modules/@assistant-ui/tap/dist/core/ResourceFiber.js";

export const renderResourceFiber: typeof upstreamRender = (fiber, props) => {
  const first = fiber.isFirstRender;
  const result = upstreamRender(fiber, props);
  // The hook count is fixed after the first render, and tasks are only added while rendering.
  if (first) fiber.cells = fiber.cells.slice();
  (result as { effectTasks: (() => void)[] }).effectTasks = result.effectTasks.slice();
  return result;
};
