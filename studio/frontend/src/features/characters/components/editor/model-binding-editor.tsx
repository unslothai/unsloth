// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { useT } from "@/i18n";
import type { ModelBinding } from "../../types";
import { EditorField } from "./editor-section";

// Radix selects take no empty value.
const CHAT_MODEL = "__chat__";

/** Which model writes a character's replies: the chat's own, or one model on one of the user's connections. */
export function ModelBindingEditor({
  binding,
  onChange,
}: {
  binding: ModelBinding | null;
  onChange: (binding: ModelBinding | null) => void;
}) {
  const t = useT();
  const providers = useExternalProvidersStore((s) => s.providers);
  const provider = binding ? providers.find((p) => p.id === binding.connectionId) : undefined;
  const gone = Boolean(binding) && !provider;
  // A model the connection no longer lists stays selectable, so opening the editor never rebinds them.
  const models = provider
    ? [...new Set([...provider.models, ...(binding?.modelId ? [binding.modelId] : [])])]
    : binding?.modelId
      ? [binding.modelId]
      : [];

  function pickConnection(id: string) {
    if (id === CHAT_MODEL) return onChange(null);
    if (id === binding?.connectionId) return;
    const next = providers.find((p) => p.id === id);
    onChange({ connectionId: id, modelId: next?.models[0] ?? "" });
  }

  return (
    <EditorField label={t("characters.editor.modelBinding")} hint={t("characters.editor.modelBindingHint")}>
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex min-w-0 flex-col gap-1 text-ui-12 text-muted-foreground">
          {t("characters.editor.modelConnection")}
          <Select value={binding?.connectionId ?? CHAT_MODEL} onValueChange={pickConnection}>
            <SelectTrigger className="h-9 w-64 max-w-full" data-testid="character-model-connection">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={CHAT_MODEL}>{t("characters.editor.modelChat")}</SelectItem>
              {providers.map((p) => (
                <SelectItem key={p.id} value={p.id}>
                  {p.name}
                </SelectItem>
              ))}
              {gone && binding ? <SelectItem value={binding.connectionId}>{binding.connectionId}</SelectItem> : null}
            </SelectContent>
          </Select>
        </label>
        {binding && models.length > 0 ? (
          <label className="flex min-w-0 flex-col gap-1 text-ui-12 text-muted-foreground">
            {t("characters.editor.modelName")}
            <Select
              value={binding.modelId || undefined}
              onValueChange={(modelId) => onChange({ connectionId: binding.connectionId, modelId })}
            >
              <SelectTrigger className="h-9 w-80 max-w-full" data-testid="character-model-name">
                <SelectValue placeholder={t("characters.editor.modelPick")} />
              </SelectTrigger>
              <SelectContent>
                {models.map((model) => (
                  <SelectItem key={model} value={model}>
                    {model}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </label>
        ) : null}
      </div>
      {gone ? <p className="text-ui-13 text-destructive">{t("characters.editor.modelGone")}</p> : null}
      {binding && provider && models.length === 0 ? (
        <p className="text-ui-13 text-muted-foreground">{t("characters.editor.modelNoModels")}</p>
      ) : null}
      {!binding && providers.length === 0 ? (
        <p className="text-ui-13 text-muted-foreground">{t("characters.editor.modelNone")}</p>
      ) : null}
    </EditorField>
  );
}
