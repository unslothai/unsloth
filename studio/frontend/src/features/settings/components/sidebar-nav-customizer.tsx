// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ChefHatIcon,
  DashboardCircleIcon,
  Download01Icon,
  DragDropVerticalIcon,
  FlimSlateIcon,
  ImageIcon,
  LibrariesIcon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  ApiIcon,
  Clock01Icon,
  AiTranslateIcon,
  MaskTheater02Icon,
  ActivityIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { Reorder, useDragControls } from "motion/react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { usePlatformStore } from "@/config/env";
import { AiSpeechIcon, TestTubeOutlineIcon, AssistantIcon } from "@/lib/hugeicons-derived";
import { useT } from "@/i18n";
import type { TranslationKey } from "@/i18n";
import type { IconSvgElement } from "@hugeicons/react";
import type {
  SidebarNavContext,
  SidebarNavItemPref,
  SidebarNavPlace,
} from "../stores/appearance-custom-store";
import {
  sidebarNavAutoAfterChoice,
  sidebarNavItemAt,
  sidebarNavRowPlace,
  useAppearanceCustomStore,
} from "../stores/appearance-custom-store";
import {
  PROJECTS_SECTION_KEY,
  useChatProjects,
  useSidebarOrganizationStore,
} from "@/features/chat";
import { HolidayNavSettingsRow } from "@/features/holiday";

const ITEM_META: Record<
  SidebarNavItemPref["id"],
  { icon: IconSvgElement; labelKey: TranslationKey }
> = {
  projects: { icon: ProjectIcon, labelKey: "shell.navigation.projects" },
  library: { icon: LibrariesIcon, labelKey: "shell.navigation.library" },
  hub: { icon: DashboardCircleIcon, labelKey: "shell.navigation.hub" },
  images: { icon: ImageIcon, labelKey: "shell.navigation.images" },
  train: { icon: TestTubeOutlineIcon, labelKey: "shell.navigation.train" },
  video: { icon: FlimSlateIcon, labelKey: "shell.navigation.video" },
  audio: { icon: AiSpeechIcon, labelKey: "shell.navigation.audio" },
  recipes: { icon: ChefHatIcon, labelKey: "shell.navigation.recipes" },
  export: { icon: Download01Icon, labelKey: "shell.navigation.export" },
  api: { icon: ApiIcon, labelKey: "shell.navigation.api" },
  tasks: { icon: Clock01Icon, labelKey: "shell.navigation.tasks" },
  translate: { icon: AiTranslateIcon, labelKey: "shell.navigation.translate" },
  characters: { icon: MaskTheater02Icon, labelKey: "shell.navigation.characters" },
  assistants: { icon: AssistantIcon, labelKey: "shell.navigation.assistants" },
  monitor: { icon: ActivityIcon, labelKey: "shell.navigation.monitor" },
};

const PLACES: readonly { place: SidebarNavPlace; labelKey: TranslationKey }[] = [
  { place: "sidebar", labelKey: "settings.appearance.sidebarNav.placeSidebar" },
  { place: "more", labelKey: "shell.navigation.more" },
  { place: "hidden", labelKey: "settings.appearance.sidebarNav.placeHidden" },
];

function FixedRow({ icon, label }: { icon: IconSvgElement; label: string }) {
  return (
    <div className="flex h-9 items-center gap-2.5 rounded-md px-2 text-muted-foreground/70">
      {/* Spacer where the drag handle sits on movable rows. */}
      <span className="size-4" aria-hidden="true" />
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="ml-2 size-4" />
      <span className="text-ui-13">{label}</span>
    </div>
  );
}

function MovableRow({
  item,
  context,
}: {
  item: SidebarNavItemPref;
  context: SidebarNavContext;
}) {
  const t = useT();
  const controls = useDragControls();
  const patch = useAppearanceCustomStore((s) => s.patch);
  const sidebarNav = useAppearanceCustomStore((s) => s.customization.sidebarNav);
  const sidebarNavAuto = useAppearanceCustomStore(
    (s) => s.customization.sidebarNavAuto,
  );
  const meta = ITEM_META[item.id];
  const place = sidebarNavRowPlace(item, sidebarNavAuto, context);
  return (
    <Reorder.Item
      value={item.id}
      dragListener={false}
      dragControls={controls}
      layout="position"
      whileDrag={{
        backgroundColor: "var(--popover)",
        boxShadow: "0 4px 16px rgb(0 0 0 / 0.18)",
        zIndex: 10,
      }}
      className="relative flex h-9 items-center gap-2.5 rounded-md px-2"
    >
      <button
        type="button"
        aria-label={t("settings.appearance.sidebarNav.dragToReorder")}
        onPointerDown={(e) => {
          e.preventDefault();
          controls.start(e);
        }}
        className="flex size-4 shrink-0 cursor-grab touch-none items-center justify-center text-muted-foreground active:cursor-grabbing"
      >
        <HugeiconsIcon
          icon={DragDropVerticalIcon}
          strokeWidth={1.75}
          className="size-4"
        />
      </button>
      <HugeiconsIcon
        icon={meta.icon}
        strokeWidth={1.75}
        className="ml-2 size-4 text-foreground/80"
      />
      <span className="text-ui-13 text-foreground">{t(meta.labelKey)}</span>
      <Select
        value={place}
        onValueChange={(next) =>
          patch({
            sidebarNav: sidebarNav.map((entry) =>
              entry.id === item.id
                ? sidebarNavItemAt(item.id, next as SidebarNavPlace)
                : entry,
            ),
            sidebarNavAuto: sidebarNavAutoAfterChoice(sidebarNavAuto, item.id),
          })
        }
      >
        <SelectTrigger
          size="sm"
          className="ml-auto w-auto border-transparent bg-transparent text-muted-foreground shadow-none dark:bg-transparent"
          aria-label={t("settings.appearance.sidebarNav.placeFor", {
            name: t(meta.labelKey),
          })}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {PLACES.map((option) => (
            <SelectItem key={option.place} value={option.place}>
              {t(option.labelKey)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </Reorder.Item>
  );
}

/** A single More row is hidden rather than given a More menu of one. */
export function SidebarNavCustomizer() {
  const t = useT();
  const sidebarNav = useAppearanceCustomStore((s) => s.customization.sidebarNav);
  const sidebarNavAuto = useAppearanceCustomStore(
    (s) => s.customization.sidebarNavAuto,
  );
  const patch = useAppearanceCustomStore((s) => s.patch);
  // Without the route: this panel describes the sidebar in general.
  const organizeBy = useSidebarOrganizationStore((s) => s.organizeBy);
  const sectionHidden = useSidebarOrganizationStore((s) =>
    s.hiddenSections.includes(PROJECTS_SECTION_KEY),
  );
  const { projects, hasLoaded } = useChatProjects();
  const projectsSectionShowing =
    organizeBy === "project" && !sectionHidden && (projects.length > 0 || hasLoaded);
  const trainAvailable = usePlatformStore(
    (s) => s.capabilitiesUnknown() || !s.isTrainUnavailable(),
  );
  const context: SidebarNavContext = {
    projectsSection: projectsSectionShowing ? "shown" : "off",
    trainAvailable,
  };
  const moreCount = sidebarNav.filter(
    (item) => sidebarNavRowPlace(item, sidebarNavAuto, context) === "more",
  ).length;
  return (
    <div className="flex flex-col rounded-[22px] border border-border/70 p-2.5">
      <FixedRow icon={PencilEdit02Icon} label={t("shell.navigation.newChat")} />
      <Reorder.Group
        axis="y"
        values={sidebarNav.map((item) => item.id)}
        onReorder={(ids: SidebarNavItemPref["id"][]) =>
          patch({
            sidebarNav: ids.flatMap(
              (id) => sidebarNav.find((entry) => entry.id === id) ?? [],
            ),
          })
        }
        className="flex flex-col"
      >
        {sidebarNav.map((item) => (
          <MovableRow
            key={item.id}
            item={item}
            context={context}
          />
        ))}
      </Reorder.Group>
      <HolidayNavSettingsRow />
      {moreCount > 1 && (
        <>
          <div className="mx-2 my-1 border-t border-border/70" />
          <FixedRow
            icon={MoreHorizontalIcon}
            label={t("settings.appearance.sidebarNav.moreHolds", {
              count: String(moreCount),
            })}
          />
        </>
      )}
    </div>
  );
}
