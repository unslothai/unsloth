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
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
// eslint-disable-next-line no-restricted-imports -- The index would bring the character chat UI along.
import { useCharactersStore } from "@/features/characters/store";
import { failedIngestions } from "@/features/rag";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import {
  type ExternalImportResult,
  type UnslothInstall,
  importUnslothInstall,
  loadUnslothInstalls,
} from "../api/external-import";

export function UnslothImportDialog({
  open,
  onOpenChange,
  onImported,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onImported: (result: ExternalImportResult) => void;
}) {
  const t = useT();
  const [path, setPath] = useState("");
  const [installs, setInstalls] = useState<UnslothInstall[]>([]);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    let cancelled = false;
    void loadUnslothInstalls().then(
      (found) => {
        if (cancelled) return;
        setInstalls(found);
        setPath((current) => current || found[0]?.path || "");
      },
      () => {
        if (!cancelled) setInstalls([]);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [open]);

  const submit = async () => {
    setImporting(true);
    setError(null);
    try {
      const result = await importUnslothInstall(path.trim());
      const assistants = useCharactersStore.getState();
      void Promise.allSettled([
        assistants.refreshIndex(),
        assistants.refresh(),
        assistants.refreshPersonas(),
      ]);
      onOpenChange(false);
      onImported(result);
      const warnAbout = (documents: string[]) => {
        if (documents.length === 0) return;
        toast.warning(t("settings.chat.documentsNotImported"), {
          description: documents.join("\n"),
        });
      };
      warnAbout(result.missingDocuments);
      void failedIngestions(result.indexingDocuments).then(warnAbout);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!importing) onOpenChange(next);
      }}
    >
      <DialogContent className="max-w-lg" showCloseButton={!importing}>
        <DialogHeader>
          <DialogTitle>{t("settings.chat.importFromUnsloth")}</DialogTitle>
          <DialogDescription>
            {t("settings.chat.importFromUnslothDialogDescription")}
          </DialogDescription>
        </DialogHeader>
        <form
          className="flex flex-col gap-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (path.trim() && !importing) void submit();
          }}
        >
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="unsloth-import-path">
              {t("settings.chat.importFromUnslothFolder")}
            </Label>
            <Input
              id="unsloth-import-path"
              value={path}
              onChange={(event) => setPath(event.target.value)}
              placeholder="~/.unsloth/studio"
              spellCheck={false}
              autoComplete="off"
              disabled={importing}
            />
            <p className="text-xs text-muted-foreground">
              {t("settings.chat.importFromUnslothFolderHint")}
            </p>
          </div>
          {installs.length > 0 && (
            <div className="flex flex-col gap-1.5">
              <p className="text-xs font-medium text-muted-foreground">
                {t("settings.chat.importFromUnslothFound")}
              </p>
              {installs.map((install) => (
                <button
                  key={install.path}
                  type="button"
                  disabled={importing}
                  onClick={() => setPath(install.path)}
                  data-selected={install.path === path.trim() || undefined}
                  className="flex items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left text-sm hover:bg-accent data-[selected]:border-primary"
                >
                  <span className="truncate font-mono text-xs">
                    {install.path}
                  </span>
                  <span className="shrink-0 text-xs text-muted-foreground">
                    {t("settings.chat.importFromUnslothChatCount", {
                      count: install.chats,
                    })}
                  </span>
                </button>
              ))}
            </div>
          )}
          {error && <p className="text-sm text-destructive">{error}</p>}
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              disabled={importing}
              onClick={() => onOpenChange(false)}
            >
              {t("common.cancel")}
            </Button>
            <Button type="submit" disabled={importing || !path.trim()}>
              {importing && <Spinner className="size-3.5 mr-1.5" />}
              {importing
                ? t("settings.chat.importingAction")
                : t("settings.chat.importChatsAction")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
