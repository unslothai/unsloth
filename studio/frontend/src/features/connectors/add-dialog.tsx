// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { type ComponentProps, useState } from "react";
import { AddBox, type AddBoxMode } from "./add-box";
import { ConnectorGallery } from "./connector-gallery";
import { ConnectorSearch } from "./connector-layout";

export type AddMode = "app" | AddBoxMode;

const TITLE = {
  app: "settings.connectors.connectApp",
  server: "settings.connectors.custom",
  github: "settings.connectors.importGithub",
  file: "settings.connectors.importFile",
} as const;

type Apps = Omit<ComponentProps<typeof ConnectorGallery>, "query" | "hasSavedResults">;

function AppPicker({ apps, onAddServer }: { apps: Apps; onAddServer: () => void }) {
  const t = useT();
  const [query, setQuery] = useState("");
  return (
    <div className="flex min-h-0 flex-col gap-1">
      <ConnectorSearch value={query} onChange={setQuery} label={t("settings.connectors.searchConnectors")} />
      <div className="@container -mx-2 h-[min(26rem,55dvh)] overflow-y-auto px-5 pb-2" data-app-picker="">
        <ConnectorGallery {...apps} query={query} hasSavedResults={false} />
      </div>
      <Button type="button" variant="ghost" className="-ms-2 self-start text-muted-foreground" onClick={onAddServer}>
        {t("settings.connectors.custom")}
      </Button>
    </div>
  );
}

export function AddDialog({ mode, onMode, apps, ...box }: {
  mode: AddMode | null;
  onMode: (mode: AddMode | null) => void;
  apps: Apps;
} & Omit<ComponentProps<typeof AddBox>, "mode">) {
  const t = useT();
  const [shown, setShown] = useState<AddMode>("app");
  if (mode && mode !== shown) setShown(mode);
  return (
    <Dialog open={mode !== null} onOpenChange={(open) => !open && onMode(null)}>
      <DialogContent className="max-h-[85dvh] max-w-lg gap-4 overflow-y-auto" data-add-dialog={shown}>
        <DialogHeader>
          <DialogTitle>{t(TITLE[shown])}</DialogTitle>
          <DialogDescription className={shown === "app" || shown === "file" ? "sr-only" : undefined}>
            {t(shown === "server" ? "settings.connectors.serverHint" : shown === "github" ? "settings.connectors.githubHint" : TITLE[shown])}
          </DialogDescription>
        </DialogHeader>
        {shown === "app"
          ? <AppPicker apps={apps} onAddServer={() => onMode("server")} />
          : <AddBox key={shown} mode={shown} {...box} />}
      </DialogContent>
    </Dialog>
  );
}
