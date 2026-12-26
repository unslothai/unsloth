// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { renderResourceFiber as upstreamRender } from "../../node_modules/@assistant-ui/tap/dist/core/ResourceFiber.js";

export {
  commitResourceFiber,
  createResourceFiber,
  unmountResourceFiber,
} from "../../node_modules/@assistant-ui/tap/dist/core/ResourceFiber.js";

export const renderResourceFiber: typeof upstreamRender = (fiber, props) => {
  const first = fiber.isFirstRender;
  const result = upstreamRender(fiber, props);
  // slice() trims V8 spare slots
  if (first) fiber.cells = fiber.cells.slice();
  (result as { effectTasks: (() => void)[] }).effectTasks = result.effectTasks.slice();
  return result;
};
