// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { lazy, Suspense, type ComponentProps } from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { LiveRepliesMenuItem as Item, LiveRepliesPill as Pill } from "./composer-toggle";

// Off the startup bundle: the item loads with the + menu, the pill only once live replies are on.
const MenuItem = lazy(() =>
  import("./composer-toggle").then((module) => ({ default: module.LiveRepliesMenuItem })),
);
const PillComponent = lazy(() =>
  import("./composer-toggle").then((module) => ({ default: module.LiveRepliesPill })),
);

export function LiveRepliesMenuItem(props: ComponentProps<typeof Item>) {
  return (
    <Suspense fallback={null}>
      <MenuItem {...props} />
    </Suspense>
  );
}

export function LiveRepliesPill(props: ComponentProps<typeof Pill>) {
  const enabled = useChatRuntimeStore((s) => s.liveRepliesEnabled);
  if (!enabled) return null;
  return (
    <Suspense fallback={null}>
      <PillComponent {...props} />
    </Suspense>
  );
}
