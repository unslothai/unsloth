// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { cn } from "@/lib/utils";
import { type ComponentProps, useState } from "react";
import { AddBox, type AddBoxMode, type AddBoxStage } from "./add-box";
import { ConnectorGallery } from "./connector-gallery";
import { ConnectorSearch } from "./connector-layout";
import type { ServerPick } from "./server-picks";

/** A pick opens the server box straight on that server. */
export type AddMode = "app" | AddBoxMode | { pick: ServerPick };

const TITLE = {
  app: "settings.connectors.connectApp",
  server: "settings.connectors.custom",
  github: "settings.connectors.importGithub",
  file: "settings.connectors.importFile",
} as const;

type Box = Omit<ComponentProps<typeof AddBox>, "mode" | "pick" | "onStage">;

function AppPicker({ apps, onAddServer }: { apps: Box["lists"]["apps"]; onAddServer: () => void }) {
  const t = useT();
  const [query, setQuery] = useState("");
  return (
    <div className="flex min-h-0 flex-col gap-1">
      <ConnectorSearch value={query} onChange={setQuery} label={t("settings.connectors.searchConnectors")} />
      <div className="@container -mx-2 h-[min(30rem,55dvh)] overflow-y-auto px-5 pb-2" data-app-picker="">
        <ConnectorGallery {...apps} query={query} hasSavedResults={false} />
      </div>
      <Button type="button" variant="ghost" className="-ms-2 self-start text-muted-foreground" onClick={onAddServer}>
        {t("settings.connectors.custom")}
      </Button>
    </div>
  );
}

export function AddDialog({ mode, onMode, ...box }: { mode: AddMode | null; onMode: (mode: AddMode | null) => void } & Box) {
  const t = useT();
  const [shown, setShown] = useState<AddMode>("app");
  const [opening, setOpening] = useState(0);
  const [stage, setStage] = useState<AddBoxStage>("start");
  const [last, setLast] = useState<AddMode | null>(null);
  if (mode !== last) {
    setLast(mode);
    if (mode) {
      setShown(mode);
      setOpening(opening + 1);
      setStage("start");
    }
  }
  const pick = typeof shown === "object" ? shown.pick : null;
  const kind = typeof shown === "object" ? "server" : shown;
  return (
    <Dialog open={mode !== null} onOpenChange={(open) => !open && onMode(null)}>
      <DialogContent
        className={cn(
          "max-h-[88dvh] gap-4 overflow-y-auto rounded-3xl !outline-none",
          kind === "app" || kind === "server" ? "sm:max-w-2xl" : "sm:max-w-lg",
        )}
        data-add-dialog={kind}
      >
        <DialogHeader className={stage === "ready" ? "sr-only" : undefined}>
          <DialogTitle>{pick ? t("settings.connectors.connectNamed", { name: pick.name }) : t(TITLE[kind])}</DialogTitle>
          <DialogDescription className={kind === "app" || kind === "file" || pick || stage !== "start" ? "sr-only" : undefined}>
            {t(kind === "server" ? "settings.connectors.serverHint" : kind === "github" ? "settings.connectors.githubHint" : TITLE[kind])}
          </DialogDescription>
        </DialogHeader>
        {kind === "app"
          ? <AppPicker apps={box.lists.apps} onAddServer={() => onMode("server")} />
          : <AddBox key={opening} mode={kind} pick={pick} onStage={setStage} {...box} />}
      </DialogContent>
    </Dialog>
  );
}
