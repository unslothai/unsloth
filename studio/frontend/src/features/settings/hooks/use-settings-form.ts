// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { settingsRequest } from "../api/request";
import { useServerSetting } from "./use-server-setting";

export function useSettingsForm<T>(path: string, message: string) {
  const { settings, saving, save } = useServerSetting<T>({
    load: () => settingsRequest<T>(path, ""),
    loadError: "",
    saveError: (cause) => {
      toast.error(message, {
        description: cause instanceof Error ? cause.message : undefined,
      });
      return message;
    },
  });
  const update = async (body: Partial<T>) =>
    (await save(() => settingsRequest<T>(path, message, { method: "PUT", body }))) !== undefined;
  return { settings, saving, update };
}
