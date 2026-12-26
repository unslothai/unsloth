// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ExampleCodeBox,
  type ExampleOs,
  ExampleToggle,
  useExampleOs,
} from "@/features/settings/components/api-example-parts";
import { useSettingsPanelPrefsStore } from "@/features/settings/stores/settings-panel-prefs-store";
import {
  API_EXAMPLE_LANGUAGES,
  type ApiExampleLanguage,
  LANGUAGE_PREFIX_RE,
  apiExampleLanguage,
  apiExampleShikiLanguage,
} from "../api-sampling-example";

export interface ApiExampleChoices {
  language: ApiExampleLanguage;
  setLanguage: (language: ApiExampleLanguage) => void;
  os: ExampleOs;
  setOs: (os: ExampleOs) => void;
}

export function useApiExampleChoices(
  baseUrl: string,
  fallback: ApiExampleLanguage,
): ApiExampleChoices {
  // The quick start and example dialog must share picks.
  const [detectedOs, setOs] = useExampleOs(baseUrl);
  const storedOs = useSettingsPanelPrefsStore((s) => s.apiExampleOs);
  const os = storedOs ?? detectedOs;
  const storedLang = useSettingsPanelPrefsStore((s) => s.apiExampleLang);
  const setStoredLang = useSettingsPanelPrefsStore((s) => s.setApiExampleLang);
  const language = apiExampleLanguage(storedLang, fallback);
  const setLanguage = (next: ApiExampleLanguage) => {
    // Swap only the language to keep the request kind.
    const stored = useSettingsPanelPrefsStore.getState().apiExampleLang;
    setStoredLang(
      stored && LANGUAGE_PREFIX_RE.test(stored)
        ? stored.replace(LANGUAGE_PREFIX_RE, next)
        : next,
    );
  };
  return { language, setLanguage, os, setOs };
}

export function ApiExampleBox({
  choices,
  code,
  fitContent,
  hasRealKey = false,
}: {
  choices: ApiExampleChoices;
  code: string;
  fitContent?: boolean;
  hasRealKey?: boolean;
}) {
  return (
    <ExampleCodeBox
      code={code}
      language={apiExampleShikiLanguage(choices.language, choices.os)}
      label="Example request"
      redactFromReload={hasRealKey}
      pills={
        <ExampleToggle
          label="Language"
          value={choices.language}
          options={API_EXAMPLE_LANGUAGES}
          onChange={choices.setLanguage}
        />
      }
      os={choices.os}
      onOsChange={choices.setOs}
      fitContent={fitContent}
    />
  );
}
