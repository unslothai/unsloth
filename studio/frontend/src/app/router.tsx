// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Link, createRouter, useRouterState } from "@tanstack/react-router";
import { Button } from "@/components/ui/button";
import { MascotImg } from "@/components/mascot-img";
import { useT } from "@/i18n";
import { parseSearch, stringifySearch } from "./router-search";
import { Route as rootRoute } from "./routes/__root";
import { Route as apiMonitorRoute } from "./routes/api";
import { Route as monitorRoute } from "./routes/monitor";
import { Route as usageRoute } from "./routes/usage";
import { Route as dataRecipesRoute } from "./routes/data-recipes";
import { Route as dataRecipeRoute } from "./routes/data-recipes.$recipeId";
import { Route as chatRoute } from "./routes/chat";
import { LegacyRoute as legacyClawRoute, Route as clawRoute } from "./routes/claw";
import { Route as exportRoute } from "./routes/export";
import { Route as imagesRoute } from "./routes/images";
import { Route as videoRoute } from "./routes/video";
import { Route as audioRoute } from "./routes/audio";
import { Route as indexRoute } from "./routes/index";
import { Route as loginRoute } from "./routes/login";
import { Route as hubRoute } from "./routes/hub";
import { Route as projectsRoute } from "./routes/projects";
import { Route as libraryRoute } from "./routes/library";
import { Route as tasksRoute } from "./routes/tasks";
import { Route as translateRoute } from "./routes/translate";
import { Route as assistantsRoute } from "./routes/assistants";
import { Route as charactersRoute } from "./routes/characters";
import { Route as characterRoute } from "./routes/characters.$characterId";
import { Route as characterEditRoute } from "./routes/characters.$characterId.edit";
import { Route as assistantSettingsRoute } from "./routes/characters.$characterId.settings";
import { Route as changePasswordRoute } from "./routes/change-password";
import { Route as settingsRoute } from "./routes/settings";
import { Route as studioRoute } from "./routes/studio";

const routeTree = rootRoute.addChildren([
  indexRoute,
  loginRoute,
  changePasswordRoute,
  hubRoute,
  settingsRoute,
  studioRoute,
  chatRoute,
  clawRoute,
  legacyClawRoute,
  projectsRoute,
  libraryRoute,
  tasksRoute,
  translateRoute,
  charactersRoute,
  assistantsRoute,
  characterRoute,
  characterEditRoute,
  assistantSettingsRoute,
  exportRoute,
  imagesRoute,
  videoRoute,
  audioRoute,
  dataRecipesRoute,
  dataRecipeRoute,
  apiMonitorRoute,
  monitorRoute,
  usageRoute,
]);

function DefaultNotFound() {
  const t = useT();
  const pathname = useRouterState({ select: (s) => s.location.pathname });

  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-4 p-8 text-center">
      <MascotImg src="Sloth emojis/sloth shy large.png" className="size-24" />
      <div className="flex flex-col items-center gap-1">
        <h1 className="font-heading font-semibold text-2xl tracking-tight">
          {t("shell.notFound.title")}
        </h1>
        <p className="text-muted-foreground text-sm break-all">
          {t("shell.notFound.description", { path: pathname })}
        </p>
      </div>
      <Button asChild>
        <Link to="/chat">{t("shell.notFound.backToChat")}</Link>
      </Button>
    </div>
  );
}

export const router = createRouter({
  routeTree,
  parseSearch,
  stringifySearch,
  defaultNotFoundComponent: DefaultNotFound,
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
