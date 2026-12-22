// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/*
 * tap's resource fibers with arrays cut to size. V8 gives an array 17 slots on its first push, and every
 * fiber keeps two for as long as its message is in the chat: its hook cells and its last effects.
 */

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
