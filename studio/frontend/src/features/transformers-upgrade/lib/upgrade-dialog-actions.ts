// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  TransformersUpgradeInfo,
  TransformersUpgradePhase,
} from "../types";

export interface UpgradeDialogActions {
  installable: boolean;
  fromMain: boolean;
  devOnly: boolean;
  customCode: boolean;
}

export function upgradeInstallVersion(
  upgrade: TransformersUpgradeInfo | null,
): string | null {
  if (upgrade?.supported_in_pypi && upgrade?.pypi_version) {
    return upgrade.pypi_version;
  }
  if (upgrade?.supported_in_main && upgrade?.main_version) {
    return upgrade.main_version;
  }
  return null;
}

/** A PyPI release auto-installs unless its scan needs consent; main and custom-code installs always ask. */
export function canAutoInstallUpgrade(
  upgrade: TransformersUpgradeInfo | null | undefined,
  trustRemoteCodeFallback: boolean,
): boolean {
  return (
    !trustRemoteCodeFallback &&
    Boolean(upgrade?.supported_in_pypi && upgrade?.pypi_version)
  );
}

export function upgradeDialogActions({
  upgrade,
  phase,
  trustRemoteCodeFallback,
  installBlocked = false,
}: {
  upgrade: TransformersUpgradeInfo | null;
  phase: TransformersUpgradePhase;
  trustRemoteCodeFallback: boolean;
  installBlocked?: boolean;
}): UpgradeDialogActions {
  const fromPypi = Boolean(upgrade?.supported_in_pypi && upgrade?.pypi_version);
  const fromMain =
    !fromPypi && Boolean(upgrade?.supported_in_main && upgrade?.main_version);
  const installable = !installBlocked && (fromPypi || fromMain);
  return {
    installable,
    fromMain,
    devOnly: !installable && !installBlocked && Boolean(upgrade?.supported_in_main),
    // Hide this button mid-install, since using it would abandon the install.
    customCode: trustRemoteCodeFallback && phase !== "installing",
  };
}
