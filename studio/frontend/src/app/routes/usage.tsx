// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getPostAuthRoute } from "@/features/auth";
import { openUsage } from "@/features/usage/usage-dialog-store";
import { validateUsageSearch } from "@/features/usage/usage-report";
import { createRoute, redirect } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/usage",
  staticData: { titleKey: "shell.navigation.usage" },
  validateSearch: validateUsageSearch,
  beforeLoad: async ({ search }) => {
    await requireAuth();
    openUsage(validateUsageSearch(search));
    throw redirect({ to: getPostAuthRoute() });
  },
  component: () => null,
});
