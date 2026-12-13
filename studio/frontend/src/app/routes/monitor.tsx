// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createRoute, lazyRouteComponent } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

const MonitorPage = lazyRouteComponent(
  () => import("@/features/monitor"),
  "MonitorPage",
);

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/monitor",
  staticData: { titleKey: "shell.navigation.monitor" },
  beforeLoad: () => requireAuth(),
  component: MonitorPage,
});
