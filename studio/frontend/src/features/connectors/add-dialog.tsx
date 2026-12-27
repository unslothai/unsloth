// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FlowActions, FlowContent, FlowHead } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { type ComponentProps, useState } from "react";
import { AddBox, type AddBoxMode } from "./add-box";
import { ConnectorGallery } from "./connector-gallery";
import { ConnectorSearch } from "./connector-layout";
import type { ServerPick } from "./server-picks";

export type AddMode = "app" | "own" | AddBoxMode | { pick: ServerPick };

type Box = Omit<ComponentProps<typeof AddBox>, "mode" | "pick" | "own" | "onBack" | "onClose">;

function AppPicker({ apps, onAddServer }: { apps: Box["lists"]["apps"]; onAddServer: () => void }) {
  const t = useT();
  const [query, setQuery] = useState("");
  return (
    <>
      <FlowHead title={t("settings.connectors.connectApp")} description={t("settings.connectors.aboutApps")} />
      <div className="sticky -top-4 z-10 -mt-4 flex bg-background pt-4 pb-1">
        <ConnectorSearch value={query} onChange={setQuery} label={t("settings.connectors.searchConnectors")} />
      </div>
      <div className="@container flex flex-col gap-6 pt-4" data-app-picker="">
        <ConnectorGallery {...apps} quiet={true} query={query} hasSavedResults={false} />
      </div>
      <FlowActions
        start={<Button type="button" variant="ghost" size="sm" className="-ms-2 text-muted-foreground" onClick={onAddServer}>{t("settings.connectors.custom")}</Button>}
      />
    </>
  );
}

export function AddDialog({ mode, onMode, onBackToSkills, ...box }: {
  mode: AddMode | null;
  onMode: (mode: AddMode | null) => void;
  onBackToSkills: () => void;
} & Box) {
  const [shown, setShown] = useState<AddMode>("app");
  const [opening, setOpening] = useState(0);
  const [last, setLast] = useState<AddMode | null>(null);
  if (mode !== last) {
    setLast(mode);
    if (mode) {
      setShown(mode);
      setOpening(opening + 1);
    }
  }
  const pick = typeof shown === "object" ? shown.pick : null;
  const kind = typeof shown === "object" || shown === "own" ? "server" : shown;
  return (
    <Dialog open={mode !== null} onOpenChange={(open) => !open && onMode(null)}>
      <FlowContent data-add-dialog={kind}>
        {kind === "app"
          ? <AppPicker apps={box.lists.apps} onAddServer={() => onMode("server")} />
          : (
            <AddBox
              key={opening} mode={kind} pick={pick} own={shown === "own"} {...box}
              onBack={kind === "server" ? undefined : onBackToSkills} onClose={() => onMode(null)}
            />
          )}
      </FlowContent>
    </Dialog>
  );
}
