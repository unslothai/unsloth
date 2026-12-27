// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { create } from "zustand";
import { type PackagesStatus, createPackagesGate } from "../utils/packages-gate";

const DEFAULT_BASE = "/api/data-recipe";

export const DATA_DESIGNER_API_BASE =
  import.meta.env.VITE_DATA_DESIGNER_API ?? DEFAULT_BASE;

export const usePackagesStatus = create<PackagesStatus | null>(() => null);

export const packagesGate = createPackagesGate({
  ask: async (action) => {
    const response = await authFetch(`${DATA_DESIGNER_API_BASE}/${action}`, {
      method: action === "packages" ? "GET" : "POST",
    });
    if (!response.ok) {
      throw new Error(await readFastApiError(response, "Request failed."));
    }
    return response.json();
  },
  show: (status) => usePackagesStatus.setState(status, true),
  refusal: () => translate("recipePackages.notInstalled"),
});
