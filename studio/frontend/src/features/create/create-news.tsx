// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CloudIcon,
  ArrowRight02Icon,
  ArrowUp02Icon,
  FlimSlateIcon,
  ImageIcon,
  MagicWand01Icon,
  PlayIcon,
  PlusSignIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { type FC, type ReactNode, useEffect, useState } from "react";

import {
  EDGE,
  INSET,
  Icon,
  IntroDialog,
  type IntroPage,
  SHEET,
} from "@/components/intro-dialog";
import { AUDIO_WORKFLOWS } from "@/features/audio/workflows";
import cloud from "@/features/images/examples/cloud.webp";
import fox from "@/features/images/examples/fox.webp";
import poppy from "@/features/images/examples/poppy.webp";
import turtle from "@/features/images/examples/turtle.webp";
import { WORKFLOW_TABS } from "@/features/images/workflows";
import { isAutomated } from "@/features/onboarding/lib/pages";
import { useOnboardingStore } from "@/features/onboarding/store";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { PaintbrushIcon } from "@/lib/paintbrush-icon";
import { cn } from "@/lib/utils";

import {
  type NewsKind,
  newsOrder,
  markNewsSeen,
  readNewsSeen,
} from "./news-seen";

const TABS: Record<NewsKind, string> = {
  images: "Images",
  video: "Video",
  audio: "Audio",
};

const TOOLS: Record<NewsKind, readonly IconSvgElement[]> = {
  images: WORKFLOW_TABS.map(({ icon }) => icon),
  video: [FlimSlateIcon, ImageIcon, ArrowRight02Icon, MagicWand01Icon],
  audio: AUDIO_WORKFLOWS.map(({ icon }) => icon),
};

const Scene: FC<{ kind: NewsKind; prompt: string; children: ReactNode }> = ({
  kind,
  prompt,
  children,
}) => (
  <div
    className={cn(
      SHEET,
      "absolute inset-x-12 top-9 -bottom-4 flex flex-col gap-2.5 overflow-hidden rounded-xl p-3.5 text-foreground text-ui-11",
    )}
  >
    <span className="flex items-center gap-1">
      <span className="me-2 font-heading text-ui-14">Create</span>
      {Object.entries(TABS).map(([id, label]) => (
        <span
          key={id}
          className={cn(
            "rounded-full px-2.5 py-1",
            id === kind ? INSET : "text-muted-foreground",
          )}
        >
          {label}
        </span>
      ))}
      <span className="ms-auto flex size-6 items-center justify-center rounded-full bg-primary text-primary-foreground">
        <Icon icon={FilterHorizontalCircleIcon} />
      </span>
    </span>
    <span className="relative flex min-h-0 flex-1">
      <span
        className={cn(
          SHEET,
          "absolute top-1.5 start-1.5 z-10 flex flex-col gap-0.5 overflow-hidden rounded-full p-0.5",
        )}
      >
        {TOOLS[kind].slice(0, 4).map((icon, index) => (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: fixed icons
            key={index}
            className={cn(
              "flex size-5.5 shrink-0 items-center justify-center rounded-full",
              index === 0 && "bg-foreground text-background",
            )}
          >
            <Icon icon={icon} className="size-3" />
          </span>
        ))}
      </span>
      {children}
    </span>
    <span
      className={cn(
        EDGE,
        "flex shrink-0 items-center gap-2 rounded-full py-1.5 ps-3.5 pe-1.5",
      )}
    >
      <span className="min-w-0 flex-1 truncate">{prompt}</span>
      <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground">
        <Icon icon={ArrowUp02Icon} />
      </span>
    </span>
  </div>
);

const Picture: FC<{ src: string; className?: string }> = ({
  src,
  className,
}) => (
  <img
    src={src}
    alt=""
    draggable={false}
    className={cn("h-full min-w-0 rounded-lg object-cover", className)}
  />
);

const Play: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn(
      "flex shrink-0 items-center justify-center rounded-full",
      className,
    )}
  >
    <Icon icon={PlayIcon} className="[&_path]:fill-current" />
  </span>
);

const WAVE = [
  30, 55, 80, 45, 65, 95, 70, 40, 60, 85, 50, 30, 45, 75, 100, 65, 40, 70, 90,
  55, 35, 60, 80, 45, 25, 50, 70, 40, 60, 30,
];

const Clip: FC<{ name: string; time: string; played: number }> = ({
  name,
  time,
  played,
}) => (
  <span
    className={cn(INSET, "flex min-h-0 flex-1 items-center gap-3 rounded-lg px-3")}
  >
    <Play className="size-7 bg-foreground text-background" />
    <span className="flex min-w-0 flex-1 flex-col gap-1">
      <span className="flex justify-between gap-2">
        <span className="truncate">{name}</span>
        <span className="text-muted-foreground tabular-nums">{time}</span>
      </span>
      <span className="flex h-6 items-center gap-0.5">
        {WAVE.map((height, index) => (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: fixed bars
            key={index}
            style={{ height: `${height}%` }}
            className={cn(
              "flex-1 rounded-full",
              index < played ? "bg-primary" : "bg-muted-foreground/30",
            )}
          />
        ))}
      </span>
    </span>
  </span>
);

const CARDS: Record<
  NewsKind,
  Omit<IntroPage, "id" | "features"> & {
    features: readonly (readonly [IconSvgElement, string])[];
  }
> = {
  images: {
    title: "Edit pictures as you view them",
    description: "All your pictures on one wall, with the tools in a side menu.",
    features: [
      [PaintbrushIcon, "Open a picture to mark it up, erase or resize it"],
      [CloudIcon, "Use a cloud model, or one on another computer"],
      [FilterHorizontalCircleIcon, "Settings moved to this icon"],
    ],
    scene: (
      <Scene kind="images" prompt="A red fox in a sunny forest">
        <span className="ms-9.5 flex min-w-0 flex-1 gap-1.5">
          <Picture src={cloud} className="flex-[6]" />
          <Picture src={poppy} className="flex-[3]" />
          <Picture src={fox} className="flex-[4]" />
        </span>
      </Scene>
    ),
  },
  video: {
    title: "Turn your pictures into video",
    description: "All your clips on one wall, with the tools in a side menu.",
    features: [
      [CloudIcon, "Use a cloud model and make several clips at once"],
      [ImageIcon, "Start from a picture in Images or the Library"],
      [FilterHorizontalCircleIcon, "Settings moved to this icon"],
    ],
    scene: (
      <Scene kind="video" prompt="A sea turtle glides over a coral reef">
        <span className="relative ms-9.5 min-w-0 flex-1">
          <Picture src={turtle} className="w-full" />
          <Play className="absolute inset-0 m-auto size-9 bg-black/50 text-white" />
          <span className="absolute end-3 bottom-2.5 text-white tabular-nums [text-shadow:0_1px_3px_rgb(0_0_0/0.6)]">
            0:05
          </span>
        </span>
      </Scene>
    ),
  },
  audio: {
    title: "All your sound in one place",
    description: "Speech, music and recordings together on one wall.",
    features: [
      [PlusSignIcon, "Add a recording with + to clone, edit or transcribe it"],
      [Search01Icon, "Search your clips by their words"],
      [FilterHorizontalCircleIcon, "Settings moved to this icon"],
    ],
    scene: (
      <Scene kind="audio" prompt="Welcome to the show, everyone">
        <span className="ms-9.5 flex min-w-0 flex-1 flex-col gap-1.5">
          <Clip name="Welcome message" time="0:08" played={13} />
          <Clip name="Calm piano at night" time="1:30" played={0} />
        </span>
      </Scene>
    ),
  },
};

export function CreateNews({
  kind,
  active,
}: { kind: NewsKind; active: boolean }) {
  const onboarding = useOnboardingStore((s) => s.pages !== null);
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(0);
  useEffect(() => {
    if (!active || onboarding || isAutomated(globalThis.navigator)) return;
    if (readNewsSeen().includes(kind)) return;
    setAt(0);
    setOpen(true);
    return () => setOpen(false);
  }, [active, onboarding, kind]);
  const order = newsOrder(kind);
  const close = () => {
    markNewsSeen(order[at]);
    setOpen(false);
  };
  return (
    <IntroDialog
      open={open}
      onOpenChange={(next) => !next && close()}
      pages={order.map((id, index) => ({
        ...CARDS[id],
        ...(index === 0 && { title: `Meet the new ${TABS[id]} page` }),
        id,
        features: CARDS[id].features.map(([icon, text]) => ({ icon, text })),
      }))}
      at={at}
      onAt={(next) => {
        markNewsSeen(order[at]);
        setAt(next);
      }}
      finish="Got it"
      onFinish={close}
    />
  );
}
