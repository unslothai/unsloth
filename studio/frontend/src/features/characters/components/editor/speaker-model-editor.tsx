// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { LoadedChatModelSlot } from "@/features/chat/components/chat-model-notice-switch";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { useT } from "@/i18n";
import { useEffect, useMemo, useState } from "react";
import { fetchServingModels } from "../../speaker-model-run";
import { speakerModelKey, speakerModelLabel, speakerModelOptions } from "../../speaker-model";
import type { CharacterModel } from "../../types";
import { EditorField } from "./editor-section";

const CHAT = "__chat";

export function SpeakerModelEditor({
  model,
  onChange,
}: {
  model: CharacterModel | null | undefined;
  onChange: (model: CharacterModel | null) => void;
}) {
  const t = useT();
  const [serving, setServing] = useState<LoadedChatModelSlot[] | null>(null);
  const rows = useChatRuntimeStore((s) => s.models);
  const providers = useExternalProvidersStore((s) => s.providers);
  const connectionsOn = useExternalProvidersStore((s) => s.connectionsEnabled);

  useEffect(() => {
    const abort = new AbortController();
    fetchServingModels(abort.signal).then(setServing, () => setServing([]));
    return () => abort.abort();
  }, []);

  const names = useMemo(() => new Map(rows.map((row) => [row.id, row.name])), [rows]);
  const options = useMemo(
    () =>
      speakerModelOptions(
        (serving ?? []).map((slot) => ({ checkpoint: slot.checkpoint ?? slot.id, quant: slot.quant ?? null })),
        connectionsOn ? providers : [],
        names,
      ),
    [serving, providers, connectionsOn, names],
  );
  const byKey = new Map(options.map((option) => [speakerModelKey(option.value), option.value]));
  // A model saved without a quant (an assistant's preferred repo) shows as the loaded quant it would use.
  const shown = model?.id && !model.variant ? (options.find((option) => option.value.id === model.id)?.value ?? model) : model;
  const current = shown?.id ? speakerModelKey(shown) : CHAT;
  const missing = model?.id && serving !== null && !byKey.has(current) ? model : null;
  const loaded = options.filter((option) => option.group === "loaded");
  const connections = options.filter((option) => option.group === "connection");

  return (
    <EditorField label={t("characters.speakerModel.section")} hint={t("characters.speakerModel.hint")} hideLabel={true}>
      <Select
        value={current}
        onValueChange={(value) => onChange(value === CHAT ? null : (byKey.get(value) ?? model ?? null))}
      >
        <SelectTrigger size="sm" className="w-full max-w-md" aria-label={t("characters.speakerModel.section")}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={CHAT}>{t("characters.speakerModel.chatDefault")}</SelectItem>
          {model?.id && !byKey.has(current) ? (
            <SelectItem value={current}>
              {serving === null
                ? speakerModelLabel(model, names)
                : t("characters.speakerModel.unavailable", { model: speakerModelLabel(model, names) })}
            </SelectItem>
          ) : null}
          {loaded.length ? (
            <>
              <SelectSeparator />
              <SelectGroup>
                <SelectLabel>{t("characters.speakerModel.loaded")}</SelectLabel>
                {loaded.map((option) => (
                  <SelectItem key={speakerModelKey(option.value)} value={speakerModelKey(option.value)}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectGroup>
            </>
          ) : null}
          {connections.length ? (
            <>
              <SelectSeparator />
              <SelectGroup>
                <SelectLabel>{t("characters.speakerModel.connections")}</SelectLabel>
                {connections.map((option) => (
                  <SelectItem key={speakerModelKey(option.value)} value={speakerModelKey(option.value)}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectGroup>
            </>
          ) : null}
        </SelectContent>
      </Select>
      {missing ? (
        <p className="text-ui-13 text-muted-foreground">
          {t("characters.speakerModel.notAvailable", { model: speakerModelLabel(missing, names) })}
        </p>
      ) : serving !== null && options.length === 0 ? (
        <p className="text-ui-13 text-muted-foreground">{t("characters.speakerModel.empty")}</p>
      ) : null}
    </EditorField>
  );
}
