// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  type PlusMenuHeadingId,
  isPlusMenuHeading,
  plusHeadingLabel,
  usePlusMenuPrefsStore,
} from "@/features/chat";
import { onceOnDoubleClick } from "@/lib/repeated-click";
import { cn } from "@/lib/utils";
import {
  type MenuPrefs,
  PLUS_MENU_HEADING_MAX,
  PLUS_MENU_SECTIONS,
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
  createContext,
  useContext,
  useRef,
  useState,
} from "react";
import { ShortcutKbd } from "@/components/ui/shortcut-kbd";
import { useShortcutLabel } from "../hooks/use-shortcut";
import { SettingsRow } from "./settings-row";

export type ItemMeta = { label: string; icon: ReactNode };

type UseMenuPrefs = <T>(selector: (state: MenuPrefs<string>) => T) => T;

interface MenuPrefsSource {
  usePrefs: UseMenuPrefs;
  headings?: Record<string, string>;
  card?: string;
}

export const MenuPrefsContext = createContext<MenuPrefsSource | null>(null);

const useMenuPrefs: UseMenuPrefs = (selector) => {
  const usePrefs = useContext(MenuPrefsContext)?.usePrefs ?? usePlusMenuPrefsStore;
  return usePrefs(selector);
};

const fixedIcon = (icon: IconSvgElement) => (
  <HugeiconsIcon icon={icon} strokeWidth={1.75} />
);

function DragHandle({
  index,
  entries,
  onPointerDown,
}: {
  index: number;
  entries: string[];
  onPointerDown: (e: PointerEvent) => void;
}) {
  const t = useT();
  const setOrder = useMenuPrefs((s) => s.setOrder);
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
  id: string;
  meta: ItemMeta;
  index: number;
  entries: string[];
  bounds: RefObject<HTMLUListElement | null>;
  onDrop: () => void;
}) {
  const controls = useDragControls();
  // Connected apps and the skill list are sections in the menu, so they read as headings here.
  const section = PLUS_MENU_SECTIONS.has(id);
  const shown = useMenuPrefs((s) => s.pins[id]);
  const togglePin = useMenuPrefs((s) => s.togglePin);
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
      className={cn("relative flex h-9 items-center gap-2.5 rounded-md px-2", section && "not-first:mt-1")}
    >
      <DragHandle
        index={index}
        entries={entries}
        onPointerDown={(e) => controls.start(e)}
      />
      {section ? null : (
        <span className="ml-2 flex size-4 items-center justify-center text-foreground/80 [&_svg]:size-4">
          {meta.icon}
        </span>
      )}
      <span className={section ? "ml-2 font-medium text-muted-foreground text-ui-14" : "text-ui-13 text-foreground"}>
        {meta.label}
      </span>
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
  entries: string[];
  bounds: RefObject<HTMLUListElement | null>;
  onDrop: () => void;
}) {
  const t = useT();
  const controls = useDragControls();
  const headings = useContext(MenuPrefsContext)?.headings;
  const label = useMenuPrefs((s) =>
    plusHeadingLabel(id, { ...headings, ...s.headingLabels }),
  );
  const renameHeading = useMenuPrefs((s) => s.renameHeading);
  const removeHeading = useMenuPrefs((s) => s.removeHeading);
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
        className="-ml-1 min-w-0 flex-1 rounded-full bg-transparent px-3 py-1.5 font-medium text-muted-foreground text-ui-14 outline-none transition-colors hover:bg-muted focus:bg-muted focus:text-foreground"
      />
      <button
        type="button"
        aria-label={t("settings.chat.menu.removeHeading")}
        title={t("settings.chat.menu.removeHeading")}
        onClick={onceOnDoubleClick(() => removeHeading(id))}
        className="flex size-6 shrink-0 items-center justify-center rounded-md text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground focus-visible:opacity-100 group-hover/heading:opacity-100 pointer-coarse:opacity-100 group-focus-within/heading:opacity-100"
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
}: { items: Partial<Record<string, ItemMeta>> }) {
  const t = useT();
  const card = useContext(MenuPrefsContext)?.card;
  const order = useMenuPrefs((s) => s.order);
  const setOrder = useMenuPrefs((s) => s.setOrder);
  const addHeading = useMenuPrefs((s) => s.addHeading);
  const listRef = useRef<HTMLUListElement>(null);
  // Swaps stay local while dragging; the store (persisted, read by both + menus) takes the drop.
  const [draft, setDraftState] = useState<string[] | null>(null);
  // Read on drop: the last swap and the release can land before a re-render.
  const draftRef = useRef<string[] | null>(null);
  const setDraft = (entries: string[] | null) => {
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
  const metas: Partial<Record<string, ItemMeta>> = {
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
    <>
    <PlusMenuKeyHints />
    <div
      data-testid="chat-menu-order"
      className={cn("flex flex-col rounded-[22px] border border-border/70 p-2.5", card)}
    >
      <button
        type="button"
        onClick={addHeading}
        className="mb-1 flex h-9 items-center gap-2.5 rounded-full px-3 text-muted-foreground text-ui-13 transition-colors hover:bg-muted hover:text-foreground"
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
    </>
  );
}

function PlusMenuKeyHints() {
  const t = useT();
  const card = useContext(MenuPrefsContext)?.card;
  const openChord = useShortcutLabel("openComposerMenu");
  const K = "settings.chat.menu.keys";
  const hints: { keys: string[]; label: string }[] = [
    { keys: openChord ? [openChord, "@"] : ["@"], label: t(`${K}.open`) },
    { keys: ["▲▼"], label: t(`${K}.select`) },
    { keys: ["→"], label: t(`${K}.submenu`) },
    { keys: ["Tab", "↩"], label: t(`${K}.choose`) },
    { keys: ["Esc"], label: t(`${K}.close`) },
  ];
  return (
    <div className={cn("mb-3 flex flex-col gap-3.5 rounded-[22px] border border-border/70 px-6 py-5", card, card && "gap-3 px-4 py-4 @md:px-5 @xl:px-6")}>
      <span className="text-ui-13 leading-none font-medium text-foreground">{t(`${K}.title`)}</span>
      <ul className={cn("flex text-ui-13 text-muted-foreground", card ? "flex-col gap-2" : "flex-wrap items-center gap-x-5 gap-y-2.5")}>
        {hints.map(({ keys, label }) => (
          <li key={label} className={cn("flex items-center gap-1.5", card && "flex-row-reverse justify-between")}>
            <span className="flex items-center gap-1.5">
              {keys.map((key, index) => (
                <span key={key} className="flex items-center gap-1.5">
                  {index > 0 ? <span aria-hidden="true">/</span> : null}
                  <ShortcutKbd>{key}</ShortcutKbd>
                </span>
              ))}
            </span>
            <span>{label}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function PlusMenuLookRows() {
  const t = useT();
  const card = useContext(MenuPrefsContext)?.card;
  const showDescriptions = useMenuPrefs((s) => s.showDescriptions);
  const setShowDescriptions = useMenuPrefs(
    (s) => s.setShowDescriptions,
  );
  const width = useMenuPrefs((s) => s.widthPercent);
  const setWidth = useMenuPrefs((s) => s.setWidthPercent);
  const widthControl = (
    <div className={cn("flex items-center gap-3", card ? "w-full" : "w-64")}>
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
        className={cn(
          "panel-field h-8 shrink-0",
          card ? "w-[calc(64px*var(--ui-space-scale,1))]" : "w-[calc(84px*var(--ui-space-scale,1))]",
        )}
        fixedWidth={true}
        size={4}
      />
    </div>
  );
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
      <SettingsRow
        label={t("settings.chat.menu.width")}
        description={t("settings.chat.menu.widthDescription")}
        below={card ? widthControl : undefined}
      >
        {card ? null : widthControl}
      </SettingsRow>
    </>
  );
}
