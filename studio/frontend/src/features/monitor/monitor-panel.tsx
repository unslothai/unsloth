// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { cn } from "@/lib/utils";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { useNavigate } from "@tanstack/react-router";
import { type ReactElement, useEffect, useRef, useState } from "react";
import { HiddenCardsHint, MonitorGrid } from "./monitor-grid";
import { IconButton, Segmented, useMonitorCards } from "./monitor-page";
import { LiveDot, MONITOR_ROOT } from "./monitor-parts";

export function MonitorPanel({ active }: { active: boolean }): ReactElement {
  const t = useT();
  const navigate = useNavigate();
  const root = useRef<HTMLDivElement>(null);
  const [onScreen, setOnScreen] = useState(false);
  const [paused, setPaused] = useState(false);
  // A closed panel stays mounted: it must not keep polling.
  useEffect(() => {
    if (!root.current) return;
    const observer = new IntersectionObserver(([entry]) => setOnScreen(entry.isIntersecting));
    observer.observe(root.current);
    return () => observer.disconnect();
  }, []);
  const { widgets, status, stale, windowMs, windowOptions, setWindowMs } = useMonitorCards(
    "overview",
    paused || !active || !onScreen,
  );
  const shownStatus = paused || (active && onScreen) ? status : null;
  const openPage = () => void navigate({ to: "/monitor" });
  return (
    <div ref={root} className="flex size-full min-h-0 flex-col bg-background" data-monitor-panel="">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2 px-3 py-2">
        <span className="flex min-w-0 items-center gap-1.5 text-ui-13 font-medium text-foreground" aria-live="polite">
          {shownStatus ? (
            <>
              <LiveDot tone={shownStatus.tone} />
              <span className="truncate">{t(shownStatus.label)}</span>
            </>
          ) : null}
        </span>
        <div className="flex items-center gap-1">
          <Segmented legend={t("monitorPage.timeWindow")} value={windowMs} options={windowOptions} onChange={setWindowMs} />
          <IconButton
            label={paused ? t("monitorPage.resume") : t("monitorPage.pause")}
            icon={paused ? PlayIcon : PauseIcon}
            sizePx={paused ? 16.5 : 18}
            pressed={paused}
            onClick={() => setPaused((value) => !value)}
          />
          <IconButton label={t("floatingPanels.monitor.openPage")} icon={ArrowUpRight01Icon} onClick={openPage} />
        </div>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
        <div className={cn(MONITOR_ROOT, "flex flex-col gap-3 transition-opacity", stale && "opacity-60")}>
          <MonitorGrid widgets={widgets} editing={false} />
          <HiddenCardsHint widgets={widgets} onShow={openPage} />
        </div>
      </div>
    </div>
  );
}
