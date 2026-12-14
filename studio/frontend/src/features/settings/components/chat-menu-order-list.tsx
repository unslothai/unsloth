// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { NumericValueInput } from "@/features/model-picker/components/numeric-value-input";
import { PLUS_MENU_WIDTH } from "@/features/chat/stores/plus-menu-prefs-store";
import { SettingsRow } from "./settings-row";
import {
  type PlusMenuItemId,
  plusOrderCustomized,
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
  const shown = usePlusMenuPrefsStore((s) => s.pins[id]);
  const togglePin = usePlusMenuPrefsStore((s) => s.togglePin);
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
      {/* Shows or hides the item in the menu; hiding is not a custom order, so sections stay. */}
      <Switch className="ml-auto" aria-label={meta.label} checked={shown} onCheckedChange={() => togglePin(id)} />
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

/** The "+" menu as it shows: at the default order, its Add, Tools and Chat sections; once arranged,
 *  one list under the fixed rows, as the menu then is. Every movable row keeps its switch. */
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
  const shown = draft ?? order;
  const reorder = (ids: PlusMenuItemId[]) => setDraft(reorderPlusSection(draftRef.current ?? order, ids));
  const drop = () => {
    if (draftRef.current) {
      setOrder(draftRef.current);
    }
    setDraft(null);
  };
  const addFiles = <FixedRow icon={fixedIcon(Attachment01Icon)} label={t("settings.chat.menu.addFiles")} />;
  const library = <FixedRow icon={fixedIcon(LibrariesIcon)} label={t("settings.chat.menu.library")} />;
  const webSearch = <FixedRow icon={fixedIcon(InternetIcon)} label={t("settings.chat.menu.webSearch")} />;
  const tools = <FixedRow icon={fixedIcon(CodeIcon)} label={t("settings.chat.menu.tools")} />;
  // Sectioned while the order is the default; the drop that arranges it switches both to one list.
  if (!plusOrderCustomized(order)) {
    const sections = sectionPlusItems(shown);
    return (
      <div data-testid="chat-menu-order" className="flex flex-col rounded-lg border border-border/70 p-1">
        <SectionLabel>{t("settings.chat.menu.groupAdd")}</SectionLabel>
        {addFiles}
        {library}
        <MovableSection ids={sections.add} items={items} onReorder={reorder} onDrop={drop} />
        <SectionLabel>{t("settings.chat.menu.groupTools")}</SectionLabel>
        {webSearch}
        {tools}
        <MovableSection ids={sections.tools} items={items} onReorder={reorder} onDrop={drop} />
        <SectionLabel>{t("settings.chat.menu.groupChat")}</SectionLabel>
        <MovableSection ids={sections.chat} items={items} onReorder={reorder} onDrop={drop} />
      </div>
    );
  }
  return (
    <div data-testid="chat-menu-order" className="flex flex-col rounded-lg border border-border/70 p-1">
      {addFiles}
      {library}
      {webSearch}
      {tools}
      <div className="mx-2 my-1 border-t border-border/70" />
      <MovableSection ids={shown} items={items} onReorder={reorder} onDrop={drop} />
    </div>
  );
}

/** How the "+" menu looks: the line after each name, and its width as a share of the composer's. */
export function PlusMenuLookRows() {
  const t = useT();
  const showDescriptions = usePlusMenuPrefsStore((s) => s.showDescriptions);
  const setShowDescriptions = usePlusMenuPrefsStore((s) => s.setShowDescriptions);
  const width = usePlusMenuPrefsStore((s) => s.widthPercent);
  const setWidth = usePlusMenuPrefsStore((s) => s.setWidthPercent);
  return (
    <>
      <SettingsRow
        label={t("settings.chat.menu.descriptions")}
        description={t("settings.chat.menu.descriptionsDescription")}
      >
        <Switch
          aria-label={t("settings.chat.menu.descriptions")}
          checked={showDescriptions}
          onCheckedChange={setShowDescriptions}
        />
      </SettingsRow>
      <SettingsRow label={t("settings.chat.menu.width")} description={t("settings.chat.menu.widthDescription")}>
        <div className="flex w-64 items-center gap-3">
          <Slider
            value={[width]}
            min={PLUS_MENU_WIDTH.min}
            max={PLUS_MENU_WIDTH.max}
            step={1}
            onValueChange={(values: number[]) => setWidth(values[0])}
            aria-label={t("settings.chat.menu.width")}
          />
          <NumericValueInput
            value={width}
            min={PLUS_MENU_WIDTH.min}
            max={PLUS_MENU_WIDTH.max}
            step={1}
            onChange={setWidth}
            ariaLabel={t("settings.chat.menu.width")}
            className="panel-field h-8 w-[calc(84px*var(--ui-space-scale,1))] shrink-0"
            fixedWidth={true}
            size={4}
          />
        </div>
      </SettingsRow>
    </>
  );
}
