// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useServerSetting } from "./use-server-setting";

interface DesktopBooleanSettingOptions {
  enabled: boolean;
  load: () => Promise<boolean | null>;
  save: (enabled: boolean) => Promise<boolean>;
  loadError: string;
  saveError: string;
}

export function useDesktopBooleanSetting({
  enabled,
  load,
  save,
  loadError,
  saveError,
}: DesktopBooleanSettingOptions) {
  const setting = useServerSetting({ enabled, load, loadError, saveError });
  const { settings: value, error, saving } = setting;
  const update = (next: boolean) => setting.save(() => save(next));

  return { value, supported: value !== null, error, saving, update };
}
