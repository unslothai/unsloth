// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- the index would load the whole Claw window at startup.
import { leaveAgent, preloadClawWindow, validateClawSearch } from "@/features/claw/startup";
import { createRoute, redirect } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { preloadPage } from "../media-page-loaders";
import { Route as rootRoute } from "./__root";

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/agent",
  staticData: { titleKey: "shell.navigation.claw" },
  validateSearch: (search: Record<string, unknown>) => validateClawSearch(search),
  beforeLoad: () => {
    preloadPage(preloadClawWindow);
    return requireAuth();
  },
  onLeave: ({ search }) => leaveAgent(search),
  component: () => null,
});

export const LegacyRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/claw",
  beforeLoad: ({ search }) => {
    throw redirect({ to: "/agent", search: validateClawSearch(search as Record<string, unknown>), replace: true });
  },
});
