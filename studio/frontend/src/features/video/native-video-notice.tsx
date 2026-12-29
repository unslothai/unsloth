// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { usePlatformStore } from "@/config/env";
import { CommandBlock } from "@/features/settings/components/agent-command-block";
import { usePersistedToggle } from "@/hooks/use-persisted-toggle";
import { type TauriRepairController, fullInstallCommand } from "@/hooks/tauri-repair-context";
import { Cancel01Icon, CheckmarkCircle02Icon, Clock01Icon, HardDriveIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";

export function NativeVideoNotice({ active, repair }: { active: boolean; repair: TauriRepairController | null }) {
  const deviceType = usePlatformStore((s) => s.deviceType);
  const isMac = deviceType === "mac";
  const [seen, setSeen] = usePersistedToggle("unsloth_video_native_notice_seen");
  const [open, setOpen] = useState(false);
  const facts = [
    { icon: HardDriveIcon, text: "Needs at least 5 GB of free disk space" },
    { icon: Clock01Icon, text: repair ? "Restarts Unsloth and can take several minutes" : "Can take several minutes" },
    { icon: CheckmarkCircle02Icon, text: "Keeps your chats, models and settings" },
  ];
  if (!active || (seen && !open)) return null;
  const close = () => {
    setOpen(false);
    setSeen(true);
  };
  const upgrade = () => {
    close();
    void repair?.upgradeToFull();
  };
  return (
    <>
    {!open && (
      <div
        role="status"
        className="create-rise create-notice mx-auto flex w-fit max-w-full items-center gap-1 rounded-full bg-white py-1 pl-4 pr-1 text-ui-13 shadow-[var(--composer-shadow)] dark:bg-card"
      >
        <span className="min-w-0 truncate">
          {isMac ? "The full install makes video faster." : "The full install adds more video models and settings."}
        </span>
        <Button size="sm" variant="ghost" className="shrink-0" onClick={() => setOpen(true)}>
          See how
        </Button>
        <Button size="icon-sm" variant="ghost" aria-label="Dismiss" className="shrink-0 rounded-full text-muted-foreground" onClick={() => setSeen(true)}>
          <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-3.5" />
        </Button>
      </div>
    )}
    <Dialog open={open} onOpenChange={(next) => !next && close()}>
      <DialogContent
        className="corner-squircle dialog-soft-surface gap-5 sm:rounded-[40px] outline-none max-sm:content-start sm:max-w-md"
        data-testid="video-native-notice"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
      >
        <DialogHeader>
          <DialogTitle>{isMac ? "Want faster video?" : "Want more video models?"}</DialogTitle>
          <DialogDescription>
            Video already works on this Chat only install. The full install adds PyTorch{" "}
            {isMac ? "for faster generation." : "for more models, restyling and training."}
          </DialogDescription>
        </DialogHeader>
        <ul className="grid gap-3 rounded-2xl bg-muted/50 px-4 py-3.5">
          {facts.map(({ icon, text }) => (
            <li key={text} className="flex items-center gap-3">
              <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4.5 shrink-0 text-muted-foreground" />
              {text}
            </li>
          ))}
        </ul>
        {!repair && (
          <div className="grid gap-2">
            <p className="text-muted-foreground">To upgrade, quit Unsloth and run this in {deviceType === "windows" ? "PowerShell" : "Terminal"}:</p>
            <CommandBlock command={fullInstallCommand(deviceType)} />
          </div>
        )}
        <DialogFooter>
          <Button variant={repair ? "ghost" : "dark"} onClick={close}>
            Done
          </Button>
          {repair && (
            <Button variant="dark" onClick={upgrade}>
              Upgrade to full install
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
    </>
  );
}
