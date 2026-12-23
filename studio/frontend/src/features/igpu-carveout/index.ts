// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export { fetchCarveoutNotice, restoreCarveoutNotice } from "./api/igpu-carveout-notice";
export {
  dismissCarveoutAdviceForModel,
  IGPU_CARVEOUT_NOTICE_DURATION_MS,
  IGPU_CARVEOUT_NOTICE_TITLE,
  IGPU_CARVEOUT_TOAST_ID,
  showCarveoutAdvice,
} from "./igpu-carveout-toast";
export {
  carveoutTipRow,
  parseCarveoutAdvice,
  type IgpuCarveoutAdvice,
  type IgpuCarveoutNoticeState,
} from "./types";
