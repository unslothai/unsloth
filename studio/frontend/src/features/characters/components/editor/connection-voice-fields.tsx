// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useVoiceSettingsStore } from "@/features/settings";
import { useT } from "@/i18n";
import type { ConnectionVoice } from "@/features/audio/api";
import { audioModelLabel } from "@/features/audio/audio-workspace-utils";
import { useState } from "react";
import type { CharacterVoice } from "../../types";
import { speechModelOptions, useSpeechCatalog, useSpeechConnections } from "./connection-voices";
import { EditorField } from "./editor-section";

const SAME = "settings";
const OTHER = "\u0000other";

export function ConnectionVoiceFields({
  voice,
  update,
}: {
  voice: CharacterVoice;
  update: (patch: Partial<CharacterVoice>) => void;
}) {
  const t = useT();
  const connections = useSpeechConnections();
  const settingsProviderId = useVoiceSettingsStore((s) => s.ttsProviderId);
  const settingsModel = useVoiceSettingsStore((s) => s.ttsProviderModel);
  const settingsConnection = connections.find((c) => c.id === settingsProviderId);
  const ownConnection = voice.providerId ? connections.find((c) => c.id === voice.providerId) : undefined;
  const connection = voice.providerId ? ownConnection : settingsConnection;
  const sameModel = connection && connection.id === settingsProviderId ? settingsModel.trim() : "";
  const models = speechModelOptions(connection, voice.providerModel, useSpeechCatalog(connection));

  return (
    <>
      <EditorField label={t("characters.voice.connection")} hint={connections.length ? t("characters.voice.connectionHint") : t("characters.voice.connectionEmpty")}>
        <Select
          value={voice.providerId ?? SAME}
          // Models and voices belong to a connection, so switching clears them.
          onValueChange={(value) =>
            update({ providerId: value === SAME ? undefined : value, providerModel: undefined, providerVoice: undefined })
          }
        >
          <SelectTrigger size="sm" className="w-64" aria-label={t("characters.voice.connection")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={SAME}>
              {settingsConnection ? t("characters.voice.connectionSame", { name: settingsConnection.name }) : t("characters.voice.sameAsSettings")}
            </SelectItem>
            {connections.length ? <SelectSeparator /> : null}
            {connections.map((option) => (
              <SelectItem key={option.id} value={option.id}>
                {option.name}
              </SelectItem>
            ))}
            {voice.providerId && !ownConnection ? <SelectItem value={voice.providerId}>{t("characters.voice.connectionMissing")}</SelectItem> : null}
          </SelectContent>
        </Select>
      </EditorField>
      <EditorField label={t("characters.voice.model")} hint={t("characters.voice.connectionModelHint")}>
        <Select value={voice.providerModel || SAME} onValueChange={(value) => update({ providerModel: value === SAME ? undefined : value, providerVoice: undefined })}>
          <SelectTrigger size="sm" className="w-64" aria-label={t("characters.voice.model")}>
            <SelectValue placeholder={t("characters.voice.modelPlaceholder")} />
          </SelectTrigger>
          <SelectContent className="max-h-[min(--spacing(72),var(--radix-select-content-available-height))]">
            <SelectItem value={SAME}>
              {sameModel ? t("characters.voice.connectionSame", { name: audioModelLabel(sameModel) }) : t("characters.voice.modelPlaceholder")}
            </SelectItem>
            {models.length ? <SelectSeparator /> : null}
            {models.map((model) => (
              <SelectItem key={model} value={model} title={model}>
                {audioModelLabel(model)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </EditorField>
    </>
  );
}

export function ConnectionVoicePicker({
  value,
  voices,
  fallback,
  onChange,
}: {
  value: string;
  voices: ConnectionVoice[];
  fallback: string;
  onChange: (voice: string) => void;
}) {
  const t = useT();
  const [typing, setTyping] = useState(false);
  const listed = !value || voices.some((voice) => voice.id === value);
  if (voices.length && listed && !typing) {
    return (
      <Select
        value={value || SAME}
        onValueChange={(next) => {
          if (next === OTHER) setTyping(true);
          else onChange(next === SAME ? "" : next);
        }}
      >
        <SelectTrigger size="sm" className="w-64" aria-label={t("characters.voice.voice")}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="max-h-[min(--spacing(72),var(--radix-select-content-available-height))]">
          <SelectItem value={SAME}>{t("characters.voice.voiceDefault", { name: fallback })}</SelectItem>
          <SelectSeparator />
          {voices.map((voice) => (
            <SelectItem key={voice.id} value={voice.id}>
              {voice.name}
            </SelectItem>
          ))}
          <SelectSeparator />
          <SelectItem value={OTHER}>{t("characters.voice.voiceOther")}</SelectItem>
        </SelectContent>
      </Select>
    );
  }
  return (
    <Input
      className="w-64"
      value={value}
      maxLength={200}
      autoFocus={typing}
      placeholder={fallback}
      aria-label={t("characters.voice.voice")}
      onChange={(event) => onChange(event.target.value)}
    />
  );
}
