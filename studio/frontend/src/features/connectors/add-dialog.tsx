// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FlowContent } from "@/components/flow-dialog";
import { Dialog } from "@/components/ui/dialog";
import { type ComponentProps, type ReactNode, useState } from "react";
import { AddBox, type AddBoxMode } from "./add-box";
import type { ServerPick } from "./server-picks";

export type AddMode = AddBoxMode | { pick: ServerPick } | { pasted: string };

type Box = Omit<ComponentProps<typeof AddBox>, "mode" | "pick" | "pasted" | "onBack" | "onClose">;

export function AddDialog({ mode, form, formOpen, onMode, onCloseForm, onByHand, onBackToSkills, ...box }: {
  mode: AddMode | null;
  /** The manual server form: the page owns it, since signing in outlives this dialog. */
  form: ReactNode;
  formOpen: boolean;
  onMode: (mode: AddMode | null) => void;
  onCloseForm: () => void;
  onByHand: () => void;
  onBackToSkills: () => void;
} & Box) {
  const [shown, setShown] = useState<AddMode>("server");
  const [opening, setOpening] = useState(0);
  const [last, setLast] = useState<AddMode | null>(null);
  // Kept through the closing animation.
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
        else onMode(null);
      }}
    >
      <FlowContent data-add-dialog={onForm ? "form" : kind}>
        {onForm ? form : (
          <AddBox
            key={opening} mode={kind} pick={pick} pasted={typeof shown === "object" && "pasted" in shown ? shown.pasted : undefined} {...box}
            onBack={kind === "server" ? onByHand : onBackToSkills} onClose={() => onMode(null)}
          />
        )}
      </FlowContent>
    </Dialog>
  );
}
