// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  type PlusMenuEntry,
  type PlusMenuHeadingId,
  type PlusMenuItemId,
  isPlusMenuHeading,
  plusHeadingLabel,
  usePlusMenuPrefsStore,
} from "@/features/chat";
import {
  PLUS_MENU_HEADING_MAX,
  PLUS_MENU_WIDTH,
} from "@/features/chat/stores/plus-menu-prefs-store";
import { NumericValueInput } from "@/features/model-picker/components/numeric-value-input";
import { useT } from "@/i18n";
import {
  Attachment01Icon,
  Cancel01Icon,
  CodeIcon,
  DragDropVerticalIcon,
  InternetIcon,
  LibrariesIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Reorder, useDragControls } from "motion/react";
import {
  type PointerEvent,
  type ReactNode,
  type RefObject,
  useRef,
  useState,
} from "react";
import { SettingsRow } from "./settings-row";

type ItemMeta = { label: string; icon: ReactNode };

const fixedIcon = (icon: IconSvgElement) => (
  <HugeiconsIcon icon={icon} strokeWidth={1.75} />
);

function DragHandle({
  index,
  entries,
  onPointerDown,
}: {
  index: number;
  entries: PlusMenuEntry[];
  onPointerDown: (e: PointerEvent) => void;
}) {
  const t = useT();
  const setOrder = usePlusMenuPrefsStore((s) => s.setOrder);
  return (
    <button
      type="button"
      aria-label={t("settings.appearance.sidebarMenu.dragToReorder")}
      onPointerDown={(e) => {
        e.preventDefault();
        onPointerDown(e);
      }}
      // Arrow keys move the row too, since a pointer drag has no keyboard path.
      onKeyDown={(e) => {
        const to =
          index + (e.key === "ArrowUp" ? -1 : e.key === "ArrowDown" ? 1 : 0);
        if (to === index || to < 0 || to >= entries.length) {
          return;
        }
        e.preventDefault();
        const next = [...entries];
        next.splice(to, 0, ...next.splice(index, 1));
        setOrder(next);
      }}
      className="flex size-4 shrink-0 cursor-grab touch-none items-center justify-center text-muted-foreground active:cursor-grabbing"
    >
      <HugeiconsIcon
        icon={DragDropVerticalIcon}
        strokeWidth={1.75}
        className="size-4"
      />
    </button>
  );
}

const DRAGGING = {
  backgroundColor: "var(--popover)",
  boxShadow: "0 4px 16px rgb(0 0 0 / 0.18)",
  zIndex: 10,
};

function ItemRow({
  id,
  meta,
  index,
  entries,
  bounds,
  onDrop,
}: {
  id: PlusMenuItemId;
  meta: ItemMeta;
  index: number;
  entries: PlusMenuEntry[];
  bounds: RefObject<HTMLUListElement | null>;
  onDrop: () => void;
}) {
  const controls = useDragControls();
  const shown = usePlusMenuPrefsStore((s) => s.pins[id]);
  const togglePin = usePlusMenuPrefsStore((s) => s.togglePin);
  return (
    <Reorder.Item
      value={id}
      data-menu-item={id}
      dragListener={false}
      dragControls={controls}
      layout="position"
      // The row stays inside the list instead of following the pointer over the rest of the tab.
      dragConstraints={bounds}
      dragElastic={0}
      onDragEnd={onDrop}
      whileDrag={DRAGGING}
      className="relative flex h-9 items-center gap-2.5 rounded-md px-2"
    >
      <DragHandle
        index={index}
        entries={entries}
        onPointerDown={(e) => controls.start(e)}
      />
      <span className="flex size-4 items-center justify-center text-foreground/80 [&_svg]:size-4">
        {meta.icon}
      </span>
      <span className="text-ui-13 text-foreground">{meta.label}</span>
      <Switch
        className="ml-auto"
        aria-label={meta.label}
        checked={shown}
        onCheckedChange={() => togglePin(id)}
      />
    </Reorder.Item>
  );
}

function HeadingRow({
  id,
  index,
  entries,
  bounds,
  onDrop,
}: {
  id: PlusMenuHeadingId;
  index: number;
  entries: PlusMenuEntry[];
  bounds: RefObject<HTMLUListElement | null>;
  onDrop: () => void;
}) {
  const t = useT();
  const controls = useDragControls();
  const label = usePlusMenuPrefsStore((s) =>
    plusHeadingLabel(id, s.headingLabels),
  );
  const renameHeading = usePlusMenuPrefsStore((s) => s.renameHeading);
  const removeHeading = usePlusMenuPrefsStore((s) => s.removeHeading);
  // Typed text stays local until the field is left, so a cleared field can be retyped.
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <Reorder.Item
      value={id}
      data-menu-heading={id}
      dragListener={false}
      dragControls={controls}
      layout="position"
      dragConstraints={bounds}
      dragElastic={0}
      onDragEnd={onDrop}
      whileDrag={DRAGGING}
      className="group/heading relative flex h-9 items-center gap-2.5 rounded-md px-2 not-first:mt-1"
    >
      <DragHandle
        index={index}
        entries={entries}
        onPointerDown={(e) => controls.start(e)}
      />
      <input
        value={draft ?? label}
        maxLength={PLUS_MENU_HEADING_MAX}
        aria-label={t("settings.chat.menu.headingName")}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          if (draft !== null) {
            renameHeading(id, draft);
          }
          setDraft(null);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.currentTarget.blur();
          }
          if (e.key === "Escape") {
            e.stopPropagation();
            setDraft(null);
            requestAnimationFrame(() => (e.target as HTMLInputElement).blur());
          }
        }}
        className="-mx-1.5 min-w-0 flex-1 rounded-md bg-transparent px-1.5 py-1 font-medium text-muted-foreground text-ui-12 outline-none transition-colors hover:bg-muted focus:bg-muted focus:text-foreground"
      />
      <button
        type="button"
        aria-label={t("settings.chat.menu.removeHeading")}
        title={t("settings.chat.menu.removeHeading")}
        onClick={() => removeHeading(id)}
        className="flex size-6 shrink-0 items-center justify-center rounded-md text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground focus-visible:opacity-100 group-hover/heading:opacity-100 group-focus-within/heading:opacity-100"
      >
        <HugeiconsIcon
          icon={Cancel01Icon}
          strokeWidth={2}
          className="size-3.5"
        />
      </button>
    </Reorder.Item>
  );
}

export function ChatMenuOrderList({
  items,
}: { items: Partial<Record<PlusMenuItemId, ItemMeta>> }) {
  const t = useT();
  const order = usePlusMenuPrefsStore((s) => s.order);
  const setOrder = usePlusMenuPrefsStore((s) => s.setOrder);
  const addHeading = usePlusMenuPrefsStore((s) => s.addHeading);
  const listRef = useRef<HTMLUListElement>(null);
  // Swaps stay local while dragging; the store (persisted, read by both + menus) takes the drop.
  const [draft, setDraftState] = useState<PlusMenuEntry[] | null>(null);
  // Read on drop: the last swap and the release can land before a re-render.
  const draftRef = useRef<PlusMenuEntry[] | null>(null);
  const setDraft = (entries: PlusMenuEntry[] | null) => {
    draftRef.current = entries;
    setDraftState(entries);
  };
  const shown = draft ?? order;
  const drop = () => {
    if (draftRef.current) {
      setOrder(draftRef.current);
    }
    setDraft(null);
  };
  const metas: Partial<Record<PlusMenuItemId, ItemMeta>> = {
    addFiles: {
      label: t("settings.chat.menu.addFiles"),
      icon: fixedIcon(Attachment01Icon),
    },
    library: {
      label: t("settings.chat.menu.library"),
      icon: fixedIcon(LibrariesIcon),
    },
    webSearch: {
      label: t("settings.chat.menu.webSearch"),
      icon: fixedIcon(InternetIcon),
    },
    tools: { label: t("settings.chat.menu.tools"), icon: fixedIcon(CodeIcon) },
    ...items,
  };
  return (
    <div
      data-testid="chat-menu-order"
      className="flex flex-col rounded-lg border border-border/70 p-1"
    >
      <button
        type="button"
        onClick={addHeading}
        className="mb-1 flex h-9 items-center gap-2.5 rounded-md px-2 text-muted-foreground text-ui-13 transition-colors hover:bg-muted hover:text-foreground"
      >
        <HugeiconsIcon
          icon={PlusSignIcon}
          strokeWidth={1.75}
          className="size-4"
        />
        {t("settings.chat.menu.addHeading")}
      </button>
      <Reorder.Group
        ref={listRef}
        axis="y"
        values={shown}
        onReorder={setDraft}
        className="flex flex-col"
      >
        {shown.map((entry, index) => {
          if (isPlusMenuHeading(entry)) {
            return (
              <HeadingRow
                key={entry}
                id={entry}
                index={index}
                entries={shown}
                bounds={listRef}
                onDrop={drop}
              />
            );
          }
          const meta = metas[entry];
          return meta ? (
            <ItemRow
              key={entry}
              id={entry}
              meta={meta}
              index={index}
              entries={shown}
              bounds={listRef}
              onDrop={drop}
            />
          ) : null;
        })}
      </Reorder.Group>
    </div>
  );
}

export function PlusMenuLookRows() {
  const t = useT();
  const showDescriptions = usePlusMenuPrefsStore((s) => s.showDescriptions);
  const setShowDescriptions = usePlusMenuPrefsStore(
    (s) => s.setShowDescriptions,
  );
  const showConnectedApps = usePlusMenuPrefsStore((s) => s.showConnectedApps);
  const setShowConnectedApps = usePlusMenuPrefsStore((s) => s.setShowConnectedApps);
  const showSkills = usePlusMenuPrefsStore((s) => s.showSkills);
  const setShowSkills = usePlusMenuPrefsStore((s) => s.setShowSkills);
  const width = usePlusMenuPrefsStore((s) => s.widthPercent);
  const setWidth = usePlusMenuPrefsStore((s) => s.setWidthPercent);
  return (
    <>
      <SettingsRow
        label={t("settings.chat.menu.connectedAppsSection")}
        description={t("settings.chat.menu.connectedAppsSectionDescription")}
      >
        <Switch
          aria-label={t("settings.chat.menu.connectedAppsSection")}
          checked={showConnectedApps}
          onCheckedChange={setShowConnectedApps}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.chat.menu.skillsSection")}
        description={t("settings.chat.menu.skillsSectionDescription")}
      >
        <Switch
          aria-label={t("settings.chat.menu.skillsSection")}
          checked={showSkills}
          onCheckedChange={setShowSkills}
        />
      </SettingsRow>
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
      <SettingsRow
        label={t("settings.chat.menu.width")}
        description={t("settings.chat.menu.widthDescription")}
      >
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
