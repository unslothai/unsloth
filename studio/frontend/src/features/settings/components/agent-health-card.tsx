// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat";
import { useT } from "@/i18n";
import { AgentIcon, CommandBlock } from "./agent-command-block";
import type { AgentDetails } from "./coding-agent-list";

export function AgentHealthCard({
  agent,
  installed,
  status,
  onCheck,
  doctor,
}: {
  agent: AgentDetails;
  installed: boolean | undefined;
  status: InferenceStatusResponse | null | undefined;
  onCheck: () => void;
  doctor: string;
}) {
  const t = useT();
  const unknown = t("settings.resources.environment.unknown");
  const engine = status?.is_mlx
    ? "MLX"
    : status?.is_gguf
      ? "GGUF"
      : status?.engine;
  return (
    <section className="flex min-w-0 flex-col gap-2.5 rounded-xl border border-border/60 p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <AgentIcon {...agent} />
          <span className="font-medium">{agent.name}</span>
          {installed !== undefined && (
            <span className="rounded-full bg-muted px-2 py-1 text-ui-10">
              {installed
                ? t("settings.agents.quickstart.installed")
                : t("settings.agents.health.notDetected")}
            </span>
          )}
        </div>
        <button
          type="button"
          className="rounded-lg border px-2.5 py-1.5 font-medium hover:bg-muted disabled:opacity-60"
          disabled={status === undefined}
          onClick={onCheck}
        >
          {t("settings.connectors.check")}
        </button>
      </div>
      <div aria-live="polite" className="space-y-1 text-ui-11 text-muted-foreground">
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={
              status
                ? "size-1.5 rounded-full bg-emerald-500"
                : "size-1.5 rounded-full bg-muted-foreground"
            }
          />
          Studio ·{" "}
          {status === undefined
            ? t("common.loading")
            : status === null
              ? t("settings.connectors.failed")
              : t("settings.connectors.connected")}
          {status && !status.active_model && (
            <span>· {t("settings.resources.liveMonitor.noModelLoaded")}</span>
          )}
        </div>
        {status?.active_model && (
          <>
            <div className="break-all font-medium text-foreground" dir="auto">
              {status.active_model}
            </div>
            <div className="flex flex-wrap gap-x-3 gap-y-1">
              {engine && (
                <span>
                  {engine} {status.gguf_variant}
                </span>
              )}
              <span>
                {t("settings.general.modelAliases.contextLength")}{" "}
                {status.context_length?.toLocaleString() ?? unknown}
              </span>
              <span>
                {t("settings.chat.menu.tools")}{" "}
                {status.supports_tools == null
                  ? unknown
                  : status.supports_tools
                    ? t("settings.resources.gpu.segmentAvailable")
                    : t("settings.about.desktopAppVersionUnavailable")}
              </span>
            </div>
          </>
        )}
      </div>
      <p className="text-ui-11 text-muted-foreground">
        {t("settings.agents.health.terminal", { agent: agent.name })}
      </p>
      <CommandBlock command={doctor} />
    </section>
  );
}
