// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type { MediaScope, RecommendedSettings, StarterEntry } from "./media-catalog";
export type { StarterOption } from "./starter-choice";
export { promptAfterStarter } from "./starter-choice";
export {
  currentMediaCatalog,
  recommendedSettingsFor,
  useImageCatalog,
  useMediaCatalog,
  useStarters,
  useVideoCatalog,
} from "./use-media-catalog";
