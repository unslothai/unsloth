// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { usePlatformStore } from "@/config/env";
import { useT } from "@/i18n";
import { openChatWindow } from "@/lib/chat-window";
import { toast } from "@/lib/toast";
import { AppWindowIcon, LayoutTwoColumnIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRouter } from "@tanstack/react-router";
import type { ComponentProps, ComponentType, ReactNode } from "react";
import type { SidebarItem } from "../hooks/use-chat-sidebar-items";
import { openSplitView } from "../side-chat-return";
import {
  OpenChatFolderItem,
  chatFolderSessionId,
} from "./open-chat-folder-item";

const FILE_MANAGERS = {
  finder: "chatMenu.finder",
  explorer: "chatMenu.explorer",
  files: "chatMenu.files",
} as const;

/** `show` brings the chat on screen when it is not already. */
export function OpenInItems({
  item,
  show,
  separator,
  Item = DropdownMenuItem,
}: {
  item: SidebarItem;
  show?: () => void;
  separator: ReactNode;
  Item?: ComponentType<ComponentProps<typeof DropdownMenuItem>>;
}) {
  const t = useT();
  const router = useRouter();
  const deviceType = usePlatformStore((state) => state.deviceType);
  const fileManager = usePlatformStore((state) => state.fileManager);
  const systemManager =
    deviceType === "mac"
      ? "finder"
      : deviceType === "windows"
        ? "explorer"
        : "files";
  const openWindow = () => {
    const { href } = router.buildLocation({
      to: "/chat",
      search: {
        ...(item.type === "single"
          ? { thread: item.id }
          : { compare: item.id }),
        ...(item.projectId ? { project: item.projectId } : {}),
      },
    });
    openChatWindow(href).catch((error: unknown) =>
      toast.error(t("chatMenu.newWindow"), {
        description: error instanceof Error ? error.message : String(error),
      }),
    );
  };
  return (
    <>
      <Item
        disabled={item.type !== "single"}
        onSelect={() => {
          show?.();
          openSplitView(`single:${item.id}`);
        }}
      >
        <HugeiconsIcon
          icon={LayoutTwoColumnIcon}
          strokeWidth={1.75}
          className="size-icon"
        />
        <span>{t("chatMenu.splitView")}</span>
      </Item>
      <Item onSelect={openWindow}>
        <HugeiconsIcon
          icon={AppWindowIcon}
          strokeWidth={1.75}
          className="size-icon"
        />
        <span>{t("chatMenu.newWindow")}</span>
      </Item>
      {chatFolderSessionId(item) ? (
        <>
          {separator}
          <OpenChatFolderItem
            item={item}
            Item={Item}
            label={t(FILE_MANAGERS[fileManager ?? systemManager])}
          />
        </>
      ) : null}
    </>
  );
}
