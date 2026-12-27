// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  type ComponentProps,
  type ReactElement,
  useEffect,
  useState,
} from "react";
import { useChatTokenLimit } from "./chat-limit";
import { formatPercent, formatReset } from "./limit";
import { type LimitDialog, LimitDialogs } from "./limit-dialogs";
import {
  dismissWarning,
  refreshTokenLimit,
  useWarningDismissed,
} from "./store";

function Action({
  className,
  ...props
}: Omit<ComponentProps<"button">, "type">) {
  return (
    <button
      type="button"
      className={cn(
        "shrink-0 cursor-pointer rounded-sm underline underline-offset-2 hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
        className,
      )}
      {...props}
    />
  );
}

/** Above the composer: from 80%, once the limit is reached, and while one more reply is allowed. */
export function LimitBanner({
  checkpoints,
}: { checkpoints?: readonly string[] }): ReactElement {
  const t = useT();
  const locale = useLocale();
  const { limit, meter } = useChatTokenLimit(checkpoints);
  const dismissed = useWarningDismissed();
  const [open, setOpen] = useState<LimitDialog>(null);
  const running = useChatRuntimeStore((s) =>
    Object.keys(s.runningByThreadId)
      .filter((id) => s.runningByThreadId[id])
      .join(),
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: each reply that starts or ends moves the count.
  useEffect(() => {
    void refreshTokenLimit();
  }, [running]);

  const reached = meter?.reached === true;
  const refusing = reached && limit?.extra_reply !== "ready";
  const time = limit ? formatReset(limit, locale) : "";

  const text = () => {
    if (!meter) return "";
    if (reached && !refusing) return t("tokenLimit.ready");
    const scope =
      meter.scope === "all"
        ? ""
        : `${t(meter.scope === "local" ? "settings.connectors.kindLocal" : "tokenLimit.cloudModels")}: `;
    const percent = formatPercent(meter, locale);
    const notice = reached ? "tokenLimit.reachedNotice" : "tokenLimit.near";
    return scope + t(notice, { percent, time });
  };

  return (
    <>
      <div role="status">
        {limit && meter && (reached || !dismissed) ? (
          <div
            className={cn(
              "mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg px-3 py-2 text-xs leading-relaxed",
              refusing
                ? "bg-amber-500/10 text-amber-900 dark:text-amber-200"
                : "bg-muted text-muted-foreground",
            )}
          >
            <span className="min-w-0 grow basis-60 text-pretty">{text()}</span>
            {refusing ? (
              <Action onClick={() => setOpen("settings")}>
                {t("tokenLimit.change")}
              </Action>
            ) : null}
            {refusing && limit.extra_reply === "available" ? (
              <Action
                className="font-medium text-foreground"
                onClick={() => setOpen("once")}
              >
                {t("tokenLimit.once")}
              </Action>
            ) : null}
            {reached ? null : (
              <Action onClick={() => dismissWarning(limit)}>
                {t("settings.resources.gpu.dismissNotice")}
              </Action>
            )}
          </div>
        ) : null}
      </div>
      <LimitDialogs limit={limit} open={open} onClose={() => setOpen(null)} />
    </>
  );
}
