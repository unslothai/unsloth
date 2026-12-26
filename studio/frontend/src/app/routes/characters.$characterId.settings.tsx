// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createRoute } from "@tanstack/react-router";
import type { ReactElement } from "react";
import { lazy } from "react";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

const AssistantSettingsPage = lazy(() =>
  import("@/features/characters/pages/assistant-settings-page").then((m) => ({
    default: m.AssistantSettingsPage,
  })),
);

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/characters/$characterId/settings",
  staticData: { titleKey: "shell.navigation.characters" },
  beforeLoad: () => requireAuth(),
  component: AssistantSettingsRoute,
});

function AssistantSettingsRoute(): ReactElement {
  const { characterId } = Route.useParams();
  return <AssistantSettingsPage key={characterId} characterId={characterId} />;
}
