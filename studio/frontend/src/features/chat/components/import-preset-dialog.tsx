// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { useState } from "react";
import { parseImportedPresets } from "../presets/preset-io";
import type { Preset } from "../presets/preset-policy";

export function ImportPresetDialog({
  open,
  onOpenChange,
  onImport,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onImport: (presets: Preset[]) => void;
}) {
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);

  function handleOpenChange(nextOpen: boolean) {
    if (!nextOpen) {
      setText("");
      setError(null);
    }
    onOpenChange(nextOpen);
  }

  function submit() {
    const parsed = parseImportedPresets(text);
    if (!parsed.ok) {
      setError(parsed.error);
      return;
    }
    onImport(parsed.presets);
    handleOpenChange(false);
  }

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="corner-squircle dialog-soft-surface gap-4 sm:max-w-lg">
        <form
          className="grid gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
        >
          <DialogHeader>
            <DialogTitle className="text-ui-21">Import preset JSON</DialogTitle>
            <DialogDescription>
              Paste a copied Run settings preset or an exported preset bundle.
              Duplicate names are numbered automatically.
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-2">
            <Textarea
              aria-label="Preset JSON"
              autoFocus
              rows={9}
              spellCheck={false}
              placeholder={'{\n  "name": "My Preset",\n  "params": {\n    "temperature": 0.7,\n    "topP": 0.9\n  }\n}'}
              value={text}
              onChange={(event) => {
                setText(event.target.value);
                if (error) setError(null);
              }}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                  event.preventDefault();
                  submit();
                }
              }}
              className="max-h-[50dvh] min-h-40 resize-y font-mono text-xs"
            />
            {error ? (
              <p className="text-ui-12 text-destructive" role="alert">
                {error}
              </p>
            ) : null}
          </div>
          <DialogFooter>
            <Button
              type="button"
              variant="ghost"
              onClick={() => handleOpenChange(false)}
            >
              Cancel
            </Button>
            <Button type="submit" disabled={!text.trim()}>
              Import
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
