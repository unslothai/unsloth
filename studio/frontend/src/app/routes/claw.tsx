// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { validateClawSearch } from "@/features/claw";
import { createRoute } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

// The Claw window is the persistent ChatPage on its claw surface (see __root.tsx), as a chat thread is.
export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/claw",
  staticData: { titleKey: "shell.navigation.claw" },
  validateSearch: (search: Record<string, unknown>) => validateClawSearch(search),
  beforeLoad: () => requireAuth(),
  component: () => null,
});
