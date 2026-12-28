// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CloudIcon,
  ArrowRight02Icon,
  ArrowUp02Icon,
  BookOpen02Icon,
  FlimSlateIcon,
  ImageIcon,
  MagicWand01Icon,
  MoreHorizontalIcon,
  MusicThreeIcon,
  PlayIcon,
  PlusSignIcon,
  PodcastIcon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { type FC, type ReactNode, useEffect, useState } from "react";

import { useSidePanelIntroDone } from "@/components/assistant-ui/side-panel-intro";
import {
  EDGE,
  INSET,
  Icon,
  IntroDialog,
  type IntroPage,
  SHEET,
} from "@/components/intro-dialog";
import { IconTile, Voice } from "@/features/audio/simple/look";
import { SIMPLE_TOOLS } from "@/features/audio/simple/tools";
import balloon from "@/features/images/examples/balloon.webp";
import cat from "@/features/images/examples/cat.webp";
import cloud from "@/features/images/examples/cloud.webp";
import fox from "@/features/images/examples/fox.webp";
import poppy from "@/features/images/examples/poppy.webp";
import turtle from "@/features/images/examples/turtle.webp";
import { WORKFLOW_TABS } from "@/features/images/workflows";
import { isAutomated } from "@/features/onboarding/lib/pages";
import { useOnboardingStore } from "@/features/onboarding/store";
import {
  FilterHorizontalCircleIcon,
  StarPointedIcon,
} from "@/lib/hugeicons-derived";
import { BulbIcon } from "@/lib/bulb-icon";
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
  audio: SIMPLE_TOOLS.map(({ icon }) => icon),
};

const Go: FC = () => (
  <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground">
    <Icon icon={ArrowUp02Icon} />
  </span>
);

const Scene: FC<{
  kind: NewsKind;
  prompt?: string;
  children: ReactNode;
}> = ({ kind, prompt, children }) => (
  <div
    className={cn(
      SHEET,
      "absolute inset-x-12 top-9 -bottom-1 flex flex-col gap-2.5 overflow-hidden rounded-xl rounded-b-none p-3.5 text-foreground text-ui-11 max-sm:inset-x-5",
    )}
  >
    <span className="flex items-center gap-1">
      <span className="me-1.5 font-heading text-ui-14">Create</span>
      <Icon icon={StarPointedIcon} className="me-1 text-muted-foreground" />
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
      <Icon
        icon={FilterHorizontalCircleIcon}
        className="ms-auto text-muted-foreground"
      />
    </span>
    <span className="relative flex min-h-0 flex-1">
      <span
        className={cn(
          SHEET,
          "absolute top-1.5 start-1.5 z-10 flex flex-col gap-0.5 overflow-hidden rounded-full p-0.5",
        )}
      >
        {TOOLS[kind].slice(0, prompt ? 4 : 6).map((icon, index) => (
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
    {prompt && (
      <span
        className={cn(
          EDGE,
          "flex shrink-0 items-center gap-2 rounded-full py-1.5 ps-3.5 pe-1.5",
        )}
      >
        <span className="min-w-0 flex-1 truncate">{prompt}</span>
        <Go />
      </span>
    )}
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

const Strip: FC<{ pictures: readonly string[]; starred: number }> = ({
  pictures,
  starred,
}) => (
  <span
    className={cn(
      SHEET,
      "flex shrink-0 flex-col gap-1.75 self-center rounded-[13px] p-1.5",
    )}
  >
    {pictures.map((src, index) => (
      <span
        key={src}
        className={cn(
          "relative block size-6.5 shrink-0 rounded-[7px]",
          index === 0 &&
            "ring-[1.5px] ring-foreground ring-offset-[1.5px] ring-offset-white dark:ring-offset-card",
        )}
      >
        <Picture src={src} className="size-full rounded-[7px]" />
        {index === starred && (
          <Icon
            icon={StarPointedIcon}
            className="absolute start-0.75 top-0.75 size-2 text-white drop-shadow-[0_1px_1px_rgb(0_0_0/0.6)] [&_path]:fill-current"
          />
        )}
      </span>
    ))}
  </span>
);

const WAVE = [
  30, 55, 80, 45, 65, 95, 70, 40, 60, 85, 50, 30, 45, 75, 100, 65, 40, 70, 90,
  55, 35, 60, 80, 45, 25, 50, 70, 40, 60, 30,
];

const Clip: FC<{
  from: number;
  art: ReactNode;
  name: string;
  about: string;
  time: string;
}> = ({ from, art, name, about, time }) => (
  <span className="flex items-center gap-2.5 px-1.5">
    {art}
    <span className="grid min-w-0 flex-1 leading-tight">
      <span className="truncate font-medium">{name}</span>
      <span className="truncate text-muted-foreground">{about}</span>
    </span>
    <span className="flex h-5 w-24 shrink-0 items-center gap-px max-sm:hidden">
      {[...WAVE.slice(from), ...WAVE.slice(0, from)].map((height, index) => (
        <span
          // biome-ignore lint/suspicious/noArrayIndexKey: fixed bars
          key={index}
          style={{ height: `${height}%` }}
          className="flex-1 rounded-full bg-muted-foreground/35"
        />
      ))}
    </span>
    <span className="text-muted-foreground tabular-nums">{time}</span>
    <Icon icon={MoreHorizontalIcon} className="text-muted-foreground" />
  </span>
);

const Chip: FC<{ icon: IconSvgElement; children: string }> = ({
  icon,
  children,
}) => (
  <span
    className={cn(
      INSET,
      "flex h-6 shrink-0 items-center gap-1 rounded-full px-2 max-sm:hidden",
    )}
  >
    <Icon icon={icon} className="size-3" />
    {children}
  </span>
);

const CARDS: Record<
  NewsKind,
  Omit<IntroPage, "id" | "title" | "features"> & {
    features: readonly (readonly [
      icon: IconSvgElement | ReactNode,
      name: string,
      text: string,
    ])[];
  }
> = {
  images: {
    description:
      "A whole new page, from the first idea to the last touch.",
    features: [
      [
        ImageIcon,
        "See it all, or just one",
        "Every picture on one big wall, or a single one up close.",
      ],
      [
        <BulbIcon key="ideas" className="size-4.5" />,
        "Never stuck for an idea",
        "Turn a few words or a picture into a full prompt.",
      ],
      [
        PaintbrushIcon,
        "Edit right where you look",
        "Erase, draw and resize without leaving the picture.",
      ],
    ],
    scene: (
      <Scene kind="images" prompt="A red fox in a sunny forest">
        <span className="ms-9.5 flex min-w-0 flex-1 gap-2">
          <Picture src={fox} className="flex-1 object-[50%_35%]" />
          <Strip pictures={[fox, balloon, cat]} starred={1} />
        </span>
      </Scene>
    ),
  },
  video: {
    description:
      "A whole new look, and more ways to get things moving.",
    features: [
      [
        ImageIcon,
        "Bring a picture to life",
        "Start from any image and turn it into a scene.",
      ],
      [
        ArrowRight02Icon,
        "Keep the story going",
        "Continue a clip from the moment it ends.",
      ],
      [
        CloudIcon,
        "Several takes at once",
        "Pick a cloud model and choose the best one.",
      ],
    ],
    scene: (
      <Scene kind="video" prompt="A sea turtle glides over a coral reef">
        <span className="ms-9.5 flex min-w-0 flex-1 gap-2">
          <span className="relative min-w-0 flex-1">
            <Picture src={turtle} className="w-full" />
            <Play className="absolute inset-0 m-auto size-9 bg-black/50 text-white" />
            <span className="absolute start-3 bottom-2.5 text-white tabular-nums [text-shadow:0_1px_3px_rgb(0_0_0/0.6)]">
              0:05
            </span>
          </span>
          <Strip pictures={[turtle, cloud, poppy]} starred={2} />
        </span>
      </Scene>
    ),
  },
  audio: {
    description:
      "A whole new studio for voices, stories and music.",
    features: [
      [
        PodcastIcon,
        "Podcasts and stories",
        "Paste a script and give every character a voice.",
      ],
      [
        UserMultipleIcon,
        "A voice of your own",
        "Copy one from a short recording, or just describe it.",
      ],
      [
        MusicThreeIcon,
        "Songs, sounds and effects",
        "Write a song, add some rain, or make it a phone call.",
      ],
    ],
    scene: (
      <Scene kind="audio">
        <span className="ms-10.5 flex min-w-0 flex-1 flex-col gap-2.5">
          <span
            className={cn(EDGE, "flex flex-col gap-3 rounded-2xl p-2 pt-2.5")}
          >
            <span className="truncate px-1.5 text-ui-12">
              Welcome to the show, everyone
            </span>
            <span className="flex items-center gap-1.5">
              <Icon icon={PlusSignIcon} className="mx-1" />
              <span
                className={cn(
                  INSET,
                  "flex h-6 items-center gap-1.5 rounded-full ps-1 pe-2.5",
                )}
              >
                <Voice name="Alba" size={17} />
                Alba
              </span>
              <Chip icon={BookOpen02Icon}>Story</Chip>
              <Chip icon={PodcastIcon}>Podcast</Chip>
              <span className="ms-auto">
                <Go />
              </span>
            </span>
          </span>
          <Clip
            from={0}
            art={
              <span className="relative size-7 shrink-0">
                <Voice name="Mina" size={19} letter={false} colour={8} />
                <Voice
                  name="Sam"
                  size={19}
                  letter={false}
                  colour={9}
                  className="absolute end-0 bottom-0 ring-2 ring-white dark:ring-card"
                />
              </span>
            }
            name="Why cats purr"
            about="Podcast, two voices"
            time="0:25"
          />
          <Clip
            from={11}
            art={<IconTile icon={MusicThreeIcon} seed="piano" size={28} />}
            name="Calm piano at night"
            about="Music"
            time="1:30"
          />
        </span>
      </Scene>
    ),
  },
};

export function CreateNewsDialog({
  first,
  open,
  onClose,
  finish = "Got it",
  onFinish = onClose,
}: {
  first: NewsKind;
  open: boolean;
  onClose: () => void;
  finish?: string;
  onFinish?: () => void;
}) {
  const [at, setAt] = useState(0);
  useEffect(() => {
    if (open) setAt(0);
  }, [open]);
  const order = newsOrder(first);
  const seen = (then: () => void) => () => {
    then();
    markNewsSeen(order[at]);
  };
  return (
    <IntroDialog
      open={open}
      onOpenChange={(next) => !next && seen(onClose)()}
      pages={order.map((id, index) => ({
        ...CARDS[id],
        title:
          index === 0
            ? `Meet the new ${TABS[id]} page`
            : `${TABS[id]}, reimagined`,
        id,
        features: CARDS[id].features.map(([icon, name, text]) => ({
          icon,
          name,
          text,
        })),
      }))}
      at={at}
      onAt={(next) => {
        markNewsSeen(order[at]);
        setAt(next);
      }}
      finish={finish}
      onFinish={seen(onFinish)}
    />
  );
}

export function CreateNews({
  kind,
  active,
}: { kind: NewsKind; active: boolean }) {
  const onboarding = useOnboardingStore((s) => s.pages !== null);
  const ready = useSidePanelIntroDone();
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!active || onboarding || !ready || isAutomated(globalThis.navigator))
      return;
    if (readNewsSeen().includes(kind)) return;
    setOpen(true);
    return () => setOpen(false);
  }, [active, onboarding, ready, kind]);
  return (
    <CreateNewsDialog first={kind} open={open} onClose={() => setOpen(false)} />
  );
}
