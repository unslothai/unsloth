// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { useT } from "@/i18n";
import { useEffect, useId, useState } from "react";
import {
  type ApiKey,
  fetchKeyModels,
  updateApiKeyModels,
} from "../api/api-keys";
import {
  type KeyModelRow,
  keyModelRows,
  keyModelsChange,
  searchKeyModels,
  tickKeyModels,
} from "../lib/api-key-models";
import { apiKeyActionMessage } from "./api-key-action-message";

export function ApiKeyModelsDialog({
  apiKey,
  onClose,
  onSaved,
}: {
  apiKey: ApiKey;
  onClose: () => void;
  onSaved: (key: ApiKey) => void;
}) {
  const t = useT();
  const id = useId();
  const [limited, setLimited] = useState(Boolean(apiKey.allowed_models));
  const [selected, setSelected] = useState(apiKey.allowed_models ?? []);
  const [listed, setListed] = useState<KeyModelRow[] | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [query, setQuery] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchKeyModels().then(
      (models) => !cancelled && setListed(models),
      () => !cancelled && setLoadFailed(true),
    );
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  const ticked = new Set(selected.map((name) => name.toLowerCase()));
  const rows = listed ? keyModelRows(listed, apiKey.allowed_models ?? []) : [];
  const shown = searchKeyModels(rows, query);
  const tick = (ids: string[], on: boolean) =>
    setSelected((current) => tickKeyModels(current, ids, on));
  const change = keyModelsChange(apiKey, limited ? selected : null);

  const save = async () => {
    if (saving) return;
    if (!change) {
      onClose();
      return;
    }
    setSaving(true);
    setError(null);
    try {
      onSaved(await updateApiKeyModels(apiKey.id, change));
    } catch (cause) {
      setError(
        apiKeyActionMessage(t("settings.apiKeys.accessError"), cause),
      );
      setSaving(false);
    }
  };

  return (
    <Dialog open={true} onOpenChange={(open) => !open && !saving && onClose()}>
      <DialogContent
        className="sm:max-w-lg max-sm:max-w-[calc(100%-2rem)]"
        showCloseButton={!saving}
      >
        <DialogHeader>
          <DialogTitle className="break-words">
            {t("settings.accounts.modelAccessTitle", { username: apiKey.name })}
          </DialogTitle>
          <DialogDescription>
            {t("settings.apiKeys.modelsHint")}
          </DialogDescription>
        </DialogHeader>
        <RadioGroup
          value={limited ? "selected" : "all"}
          onValueChange={(value) => setLimited(value === "selected")}
          disabled={saving}
          className="gap-2.5"
        >
          {(["all", "selected"] as const).map((option) => (
            <label
              key={option}
              htmlFor={`${id}-${option}`}
              className="flex items-center gap-2.5 text-sm"
            >
              <RadioGroupItem id={`${id}-${option}`} value={option} />
              {option === "all"
                ? t("settings.apiKeys.modelsAll")
                : t("settings.apiKeys.modelsOnly")}
            </label>
          ))}
        </RadioGroup>
        {limited ? (
          <div className="flex min-w-0 flex-col gap-2">
            <div className="flex items-center gap-2">
              <Input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={t("common.search")}
                aria-label={t("common.search")}
                className="h-control min-w-0 flex-1 text-sm"
              />
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={saving || shown.length === 0}
                onClick={() => tick(shown.map((row) => row.id), true)}
              >
                {t("settings.mcp.tools.selectAll")}
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={saving || shown.length === 0}
                onClick={() => tick(shown.map((row) => row.id), false)}
              >
                {t("studio.dataset.clear")}
              </Button>
            </div>
            <div className="hover-scrollbar flex max-h-72 min-h-24 flex-col overflow-y-auto rounded-xl border border-border/60 p-1">
              {loadFailed ? (
                <div
                  role="alert"
                  className="flex items-center gap-2 p-2 text-xs text-destructive"
                >
                  {t("settings.apiKeys.modelsLoadError")}
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      setLoadFailed(false);
                      setAttempt((n) => n + 1);
                    }}
                  >
                    {t("scheduledTasks.retry")}
                  </Button>
                </div>
              ) : shown.length === 0 ? (
                <p className="p-2 text-xs text-muted-foreground">
                  {listed === null
                    ? t("settings.general.modelAliases.loadingModels")
                    : rows.length === 0
                      ? t("settings.general.modelAliases.noModels")
                      : t("studio.modelPicker.noModelsFound")}
                </p>
              ) : (
                shown.map((row) => {
                  const note = row.missing
                    ? t("settings.apiKeys.modelsMissing")
                    : row.aliasFor
                      ? t("settings.apiKeys.modelsAlias", {
                          model: row.aliasFor,
                        })
                      : row.loaded
                        ? t("settings.general.modelAliases.loadedModels")
                        : null;
                  return (
                    <label
                      key={row.id}
                      className="flex min-h-menu-row shrink-0 items-center gap-2.5 rounded-lg px-2 py-1.5 text-sm hover:bg-muted"
                    >
                      <Checkbox
                        checked={ticked.has(row.id.toLowerCase())}
                        disabled={saving}
                        onCheckedChange={(on) => tick([row.id], on === true)}
                      />
                      <span className="min-w-0 truncate" title={row.id}>
                        {row.id}
                      </span>
                      {note ? (
                        <span
                          className="ml-auto max-w-[45%] shrink-0 truncate text-xs text-muted-foreground"
                          title={note}
                        >
                          {note}
                        </span>
                      ) : null}
                    </label>
                  );
                })
              )}
            </div>
            <p className="text-xs text-muted-foreground" aria-live="polite">
              {t("claudeAgent.modelsSelected", {
                count: String(selected.length),
              })}
            </p>
            {change?.access ? (
              <p className="text-xs text-muted-foreground">
                {t("settings.apiKeys.modelsNarrow")}
              </p>
            ) : null}
          </div>
        ) : null}
        {error ? (
          <p role="alert" className="break-words text-xs text-destructive">
            {error}
          </p>
        ) : null}
        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            disabled={saving}
            onClick={onClose}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            variant="dark"
            disabled={saving}
            onClick={() => void save()}
          >
            {t(saving ? "common.saving" : "common.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
