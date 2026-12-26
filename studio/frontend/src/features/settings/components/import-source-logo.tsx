// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ExternalImportSource } from "../api/external-import";
import { AgentIcon } from "./agent-command-block";

const SOURCE_ICONS: Record<
  ExternalImportSource | "llamacpp",
  Parameters<typeof AgentIcon>[0]
> = {
  claude: { logo: "anthropic" },
  codex: { logo: "openai" },
  cursor: {
    icon: "cursor-light.svg",
    darkIcon: "cursor-dark.svg",
    compact: true,
  },
  t3code: { mark: "T3", color: "#161616" },
  opencode: {
    icon: "opencode-light.svg",
    darkIcon: "opencode-dark.svg",
    compact: true,
  },
  dsh: { logo: "deepseek" },
  lmstudio: {
    icon: "lmstudio-light.svg",
    darkIcon: "lmstudio-dark.svg",
    compact: true,
  },
  llamacpp: { icon: "llamacpp-light.svg", darkIcon: "llamacpp-dark.svg" },
  ollama: { logo: "ollama" },
  strata: { icon: "strata-light.svg", darkIcon: "strata-dark.svg" },
  pi: { icon: "pi-light.svg", darkIcon: "pi-dark.svg", compact: true },
  gemini: { logo: "gemini" },
  hermes: { icon: "hermes.png" },
};

export function ImportSourceLogo({
  source,
}: { source: keyof typeof SOURCE_ICONS }) {
  return <AgentIcon {...SOURCE_ICONS[source]} />;
}
