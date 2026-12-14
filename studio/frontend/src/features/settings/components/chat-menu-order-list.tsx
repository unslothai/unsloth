// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PlusMenuItemId,
  reorderPlusSection,
  sectionPlusItems,
  usePlusMenuPrefsStore,
} from "@/features/chat";
import { useT } from "@/i18n";
import {
  Attachment01Icon,
  CodeIcon,
  DragDropVerticalIcon,
  InternetIcon,
  LibrariesIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Reorder, useDragControls } from "motion/react";
import { type ReactNode, type RefObject, useRef, useState } from "react";

type ItemMeta = { label: string; icon: ReactNode };

function SectionLabel({ children }: { children: ReactNode }) {
  return <div className="px-2 pt-2.5 pb-1 text-ui-12 text-muted-foreground">{children}</div>;
}

// Same row as the Profile menu customizer (sidebar-menu-customizer.tsx).
function FixedRow({ icon, label }: { icon: ReactNode; label: string }) {
  return (
    <div className="flex h-9 items-center gap-2.5 rounded-md px-2 text-muted-foreground/70">
      <span className="size-4" aria-hidden="true" />
      <span className="flex size-4 items-center justify-center [&_svg]:size-4">{icon}</span>
      <span className="text-ui-13">{label}</span>
    </div>
  );
}

const fixedIcon = (icon: IconSvgElement) => <HugeiconsIcon icon={icon} strokeWidth={1.75} />;

function MovableRow({
  id,
  meta,
  index,
  ids,
  bounds,
  onDrop,
}: {
  id: PlusMenuItemId;
  meta: ItemMeta;
  index: number;
  ids: PlusMenuItemId[];
  bounds: RefObject<HTMLUListElement | null>;
  onDrop: () => void;
}) {
  const t = useT();
  const controls = useDragControls();
  const setOrder = usePlusMenuPrefsStore((s) => s.setOrder);
  return (
    <Reorder.Item
      value={id}
      data-menu-item={id}
      dragListener={false}
      dragControls={controls}
      layout="position"
      // The row stays inside its section instead of following the pointer over the rest of the tab.
      dragConstraints={bounds}
      dragElastic={0}
      onDragEnd={onDrop}
      whileDrag={{
        backgroundColor: "var(--popover)",
        boxShadow: "0 4px 16px rgb(0 0 0 / 0.18)",
        zIndex: 10,
      }}
      className="relative flex h-9 items-center gap-2.5 rounded-md px-2"
    >
      <button
        type="button"
        aria-label={t("settings.appearance.sidebarMenu.dragToReorder")}
        onPointerDown={(e) => {
          e.preventDefault();
          controls.start(e);
        }}
        // Arrow keys move the row too, since a pointer drag has no keyboard path.
        onKeyDown={(e) => {
          const to = index + (e.key === "ArrowUp" ? -1 : e.key === "ArrowDown" ? 1 : 0);
          if (to === index || to < 0 || to >= ids.length) {
            return;
          }
          e.preventDefault();
          const next = [...ids];
          next.splice(to, 0, ...next.splice(index, 1));
          setOrder(reorderPlusSection(usePlusMenuPrefsStore.getState().order, next));
        }}
        className="flex size-4 shrink-0 cursor-grab touch-none items-center justify-center text-muted-foreground active:cursor-grabbing"
      >
        <HugeiconsIcon icon={DragDropVerticalIcon} strokeWidth={1.75} className="size-4" />
      </button>
      <span className="flex size-4 items-center justify-center text-foreground/80 [&_svg]:size-4">
        {meta.icon}
      </span>
      <span className="text-ui-13 text-foreground">{meta.label}</span>
    </Reorder.Item>
  );
}

function MovableSection({
  ids,
  items,
  onReorder,
  onDrop,
}: {
  ids: PlusMenuItemId[];
  items: Record<PlusMenuItemId, ItemMeta>;
  onReorder: (ids: PlusMenuItemId[]) => void;
  onDrop: () => void;
}) {
  const listRef = useRef<HTMLUListElement>(null);
  return (
    <Reorder.Group ref={listRef} axis="y" values={ids} onReorder={onReorder} className="flex flex-col">
      {ids.map((id, index) => (
        <MovableRow
          key={id}
          id={id}
          meta={items[id]}
          index={index}
          ids={ids}
          bounds={listRef}
          onDrop={onDrop}
        />
      ))}
    </Reorder.Group>
  );
}

/** The "+" menu as it lays out: Add, Tools and Chat. Rows drag within their own section, since the
 *  menu places each item by kind; the fixed rows mark where the movable ones sit. */
export function ChatMenuOrderList({ items }: { items: Record<PlusMenuItemId, ItemMeta> }) {
  const t = useT();
  const order = usePlusMenuPrefsStore((s) => s.order);
  const setOrder = usePlusMenuPrefsStore((s) => s.setOrder);
  // Swaps stay local while dragging; the store (persisted, read by both + menus) takes the drop.
  const [draft, setDraftState] = useState<PlusMenuItemId[] | null>(null);
  // Read on drop: the last swap and the release can land before a re-render.
  const draftRef = useRef<PlusMenuItemId[] | null>(null);
  const setDraft = (ids: PlusMenuItemId[] | null) => {
    draftRef.current = ids;
    setDraftState(ids);
  };
  const sections = sectionPlusItems(draft ?? order);
  const reorder = (ids: PlusMenuItemId[]) => setDraft(reorderPlusSection(draftRef.current ?? order, ids));
  const drop = () => {
    if (draftRef.current) {
      setOrder(draftRef.current);
    }
    setDraft(null);
  };
  return (
    <div data-testid="chat-menu-order" className="flex flex-col rounded-lg border border-border/70 p-1">
      <SectionLabel>{t("settings.chat.menu.groupAdd")}</SectionLabel>
      <FixedRow icon={fixedIcon(Attachment01Icon)} label={t("settings.chat.menu.addFiles")} />
      <FixedRow icon={fixedIcon(LibrariesIcon)} label={t("settings.chat.menu.library")} />
      {sections.add.map((id) => (
        <FixedRow key={id} icon={items[id].icon} label={items[id].label} />
      ))}
      <SectionLabel>{t("settings.chat.menu.groupTools")}</SectionLabel>
      <FixedRow icon={fixedIcon(InternetIcon)} label={t("settings.chat.menu.webSearch")} />
      <FixedRow icon={fixedIcon(CodeIcon)} label={t("settings.chat.menu.tools")} />
      <MovableSection ids={sections.tools} items={items} onReorder={reorder} onDrop={drop} />
      <SectionLabel>{t("settings.chat.menu.groupChat")}</SectionLabel>
      <MovableSection ids={sections.chat} items={items} onReorder={reorder} onDrop={drop} />
    </div>
  );
}
