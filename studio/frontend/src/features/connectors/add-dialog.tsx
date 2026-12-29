// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FlowActions, FlowContent, FlowHead } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { type ComponentProps, type ReactNode, useState } from "react";
import { AddBox, type AddBoxMode } from "./add-box";
import { ConnectorGallery } from "./connector-gallery";
import { ConnectorSearch } from "./connector-layout";
import type { ServerPick } from "./server-picks";

export type AddMode = "app" | AddBoxMode | { pick: ServerPick } | { pasted: string };

type Box = Omit<ComponentProps<typeof AddBox>, "mode" | "pick" | "pasted" | "onBack" | "onClose">;

function AppPicker({ apps, onAddServer }: { apps: Box["apps"]; onAddServer: () => void }) {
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

export function AddDialog({ mode, form, formOpen, onMode, onLeave, onCloseForm, onByHand, onBackToSkills, ...box }: {
  mode: AddMode | null;
  form: ReactNode;
  formOpen: boolean;
  onMode: (mode: AddMode | null) => void;
  onLeave: (leave: () => void) => void;
  onCloseForm: () => void;
  onByHand: () => void;
  onBackToSkills: () => void;
} & Box) {
  const [shown, setShown] = useState<AddMode>("app");
  const [opening, setOpening] = useState(0);
  const [last, setLast] = useState<AddMode | null>(null);
  const [onForm, setOnForm] = useState(false);
  if (formOpen && !onForm) setOnForm(true);
  if (mode && onForm) setOnForm(false);
  if (mode !== last) {
    setLast(mode);
    if (mode) {
      setShown(mode);
      setOpening(opening + 1);
    }
  }
  const pick = typeof shown === "object" && "pick" in shown ? shown.pick : null;
  const kind = typeof shown === "object" ? "server" : shown;
  return (
    <Dialog
      open={mode !== null || formOpen}
      onOpenChange={(open) => {
        if (open) return;
        if (formOpen) onCloseForm();
        else onLeave(() => onMode(null));
      }}
    >
      <FlowContent data-add-dialog={onForm ? "form" : kind}>
        {onForm ? form : kind === "app" ? <AppPicker apps={box.apps} onAddServer={onByHand} /> : (
          <AddBox
            key={opening} mode={kind} pick={pick} pasted={typeof shown === "object" && "pasted" in shown ? shown.pasted : undefined} {...box}
            onBack={kind === "server" ? onByHand : onBackToSkills} onClose={() => onMode(null)}
          />
        )}
      </FlowContent>
    </Dialog>
  );
}
