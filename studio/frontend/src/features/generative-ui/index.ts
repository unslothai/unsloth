// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Keep this entry light: the chat thread imports it on startup. The renderer and
// the OpenUI component library are loaded lazily by the tool row.
export { GenerativeUiToolUI } from "./tool-ui.tsx";
export {
  GENERATIVE_UI_TOOL_NAME,
  MAX_OPENUI_CHARS,
  DEFAULT_GENERATIVE_UI_MODE,
  generativeUiEnabled,
  generativeUiModeInstructionFor,
  normaliseGenerativeUiMode,
  type GenerativeUiMode,
} from "./types.ts";
