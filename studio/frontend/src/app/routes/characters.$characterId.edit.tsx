// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createRoute } from "@tanstack/react-router";
import type { ReactElement } from "react";
import { lazy } from "react";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

const CharacterEditorPage = lazy(() =>
  import("@/features/characters/pages/character-editor-page").then((m) => ({
    default: m.CharacterEditorPage,
  })),
);

export type CharacterEditSearch = { assistant?: true };

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  // `new` creates a character; any other id edits that one.
  path: "/characters/$characterId/edit",
  staticData: { titleKey: "shell.navigation.characters" },
  validateSearch: (search: Record<string, unknown>): CharacterEditSearch =>
    search.assistant === true || search.assistant === "true" ? { assistant: true } : {},
  beforeLoad: () => requireAuth(),
  component: CharacterEditorRoute,
});

function CharacterEditorRoute(): ReactElement {
  const { characterId } = Route.useParams();
  const { assistant } = Route.useSearch();
  const newKind = assistant ? "assistant" : "character";
  return (
    <CharacterEditorPage
      key={`${characterId}-${newKind}`}
      characterId={characterId === "new" ? null : characterId}
      newKind={newKind}
    />
  );
}
