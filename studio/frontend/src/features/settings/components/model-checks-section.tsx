// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import { type ModelChecks, loadModelChecks, updateModelChecks } from "../api/model-checks";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import { ProtectionSwitchRow } from "./protection-switch-row";
import { SettingsSection } from "./settings-section";

const CHECKS = ["gguf", "remoteCode"] as const;

export function ModelChecksSection() {
  const t = useT();
  const [checks, setChecks] = useState<ModelChecks | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let live = true;
    loadModelChecks(t("settings.sandbox.modelChecks.loadError"))
      .then((stored) => {
        if (live) setChecks(stored);
      })
      .catch((err) => {
        if (live && !isSettingsRouteAbsent(err)) setError(err.message ?? String(err));
      });
    return () => {
      live = false;
    };
  }, [t]);

  if (!checks && !error) return null;
  const save = async (check: keyof ModelChecks, on: boolean) => {
    setSaving(true);
    setError(null);
    try {
      setChecks(await updateModelChecks({ [check]: on }, t("settings.sandbox.modelChecks.saveError")));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };
  return (
    <SettingsSection title={t("settings.sandbox.modelChecks.title")}>
      {checks
        ? CHECKS.map((check) => (
            <ProtectionSwitchRow
              key={check}
              label={t(`settings.sandbox.modelChecks.${check}.label`)}
              description={t(`settings.sandbox.modelChecks.${check}.description`)}
              checked={checks[check]}
              disabled={saving}
              onChange={(on) => void save(check, on)}
              offTitle={t(`settings.sandbox.modelChecks.${check}.offTitle`)}
              offDescription={t(`settings.sandbox.modelChecks.${check}.offDescription`)}
            />
          ))
        : null}
      {error ? (
        <p role="alert" className="text-xs text-destructive">
          {error}
        </p>
      ) : null}
    </SettingsSection>
  );
}
