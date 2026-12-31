// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import { useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import {
  ArrowUpRight01Icon,
  LinkSquare02Icon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Fragment, type ReactElement, type ReactNode } from "react";
import { useBrowserStore } from "./store";

export const CONTEXT_MENU = "browser-menu unsloth-plus-menu sidebar-row-menu w-56";
const MENU_ICON = "size-icon";

export function MenuRow({
  icon,
  children,
  onSelect,
  destructive,
}: {
  icon: IconSvgElement;
  children: ReactNode;
  onSelect: () => void;
  destructive?: boolean;
}) {
  return (
    <ContextMenuItem
      onSelect={onSelect}
      variant={destructive ? "destructive" : "default"}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className={MENU_ICON} />
      {children}
    </ContextMenuItem>
  );
}

type LinkAction = { icon: IconSvgElement; label: string; onSelect: () => void };

/** What a link's menus offer, one array per separated group. */
export function useLinkActions(url: string, tabId?: string): LinkAction[][] {
  const t = useT();
  const { navigate, openUrl } = useBrowserStore.getState();
  return [
    [
      ...(tabId
        ? [{ icon: ArrowUpRight01Icon, label: t("browser.suggestedMenu.open"), onSelect: () => navigate(tabId, { url }) }]
        : []),
      { icon: PlusSignIcon, label: t("browser.suggestedMenu.openInNewTab"), onSelect: () => openUrl(url, { newTab: true }) },
      { icon: LinkSquare02Icon, label: t("browser.openExternal"), onSelect: () => openExternalLink(url) },
    ],
    [
      {
        icon: Copy01Icon,
        label: t("browser.copyLink"),
        onSelect: () => void copyToClipboard(url).then((ok) => ok && toast.success(t("browser.linkCopied"))),
      },
    ],
  ];
}

export function LinkContextMenu({
  url,
  tabId,
  extra,
  onCloseAutoFocus,
  children,
}: {
  url: string | null;
  tabId?: string;
  extra?: ReactNode;
  onCloseAutoFocus?: (event: Event) => void;
  children: ReactElement;
}) {
  const groups = useLinkActions(url ?? "", tabId);
  return (
    <ContextMenu>
      <ContextMenuTrigger asChild={true}>{children}</ContextMenuTrigger>
      <ContextMenuContent className={CONTEXT_MENU} onCloseAutoFocus={onCloseAutoFocus}>
        {url ? (
          <>
            {groups.map((group, index) => (
              <Fragment key={group[0].label}>
                {index > 0 ? <ContextMenuSeparator /> : null}
                {group.map(({ icon, label, onSelect }) => (
                  <MenuRow key={label} icon={icon} onSelect={onSelect}>
                    {label}
                  </MenuRow>
                ))}
              </Fragment>
            ))}
            {extra ? <ContextMenuSeparator /> : null}
          </>
        ) : null}
        {extra}
      </ContextMenuContent>
    </ContextMenu>
  );
}
