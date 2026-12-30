// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CloudIcon,
  ArrowRight02Icon,
  ArrowUp02Icon,
  FlimSlateIcon,
  ImageIcon,
  MagicWand01Icon,
  MusicThreeIcon,
  PlayIcon,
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
import { Voice } from "@/features/audio/simple/look";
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
  prompt: string;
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
      <Go />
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

const VOICES = [
  { name: "Mina", colour: 8, size: 34, className: "opacity-55" },
  { name: "Sam", colour: 5, size: 50 },
  { name: "Alba", colour: 0, size: 72 },
  { name: "Iris", colour: 3, size: 50 },
  { name: "Walter", colour: 9, size: 34, className: "opacity-55" },
];
const WAVE = [
  20, 35, 55, 40, 70, 95, 60, 80, 45, 65, 100, 75, 50, 85, 60, 35, 55, 40, 25,
];

const Voices: FC = () => (
  <span
    className={cn(
      INSET,
      "ms-9.5 flex min-w-0 flex-1 flex-col items-center justify-center gap-2 overflow-hidden rounded-lg",
    )}
  >
    <span className="flex shrink-0 items-center gap-3.5 max-sm:gap-2">
      {VOICES.map(({ name, colour, size, className }) => (
        <span key={name} className={cn("relative", className)}>
          <Voice name={name} colour={colour} size={size} letter={false} />
          {name === "Alba" && (
            <Play className="absolute inset-0 m-auto size-6.5 bg-white text-black shadow-sm" />
          )}
        </span>
      ))}
    </span>
    <span className="flex h-3.5 items-center gap-0.5">
      {WAVE.map((height, index) => (
        <span
          // biome-ignore lint/suspicious/noArrayIndexKey: fixed bars
          key={index}
          style={{ height: `${height}%` }}
          className={cn(
            "w-0.5 rounded-full",
            index < 8 ? "bg-foreground" : "bg-muted-foreground/35",
          )}
        />
      ))}
    </span>
  </span>
);

const WELCOME = {
  title: "Meet Unsloth Creative Studio",
  description: "One place to make images, video and audio.",
};

const CARDS: Record<
  NewsKind,
  Omit<IntroPage, "id" | "features"> & {
    features: readonly (readonly [
      icon: IconSvgElement | ReactNode,
      name: string,
      text: string,
    ])[];
  }
> = {
  images: {
    title: "Make and edit images",
    description: "From the first idea to the last touch.",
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
    title: "Turn ideas into video",
    description: "Start from words, a picture or a clip you already have.",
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
    title: "Create voices, music and sound",
    description: "Read a script aloud, tell a story or write a song.",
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
        "Music and sound effects",
        "Describe a song, falling rain or a slamming door.",
      ],
    ],
    scene: (
      <Scene kind="audio" prompt="Welcome to the show, everyone">
        <Voices />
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
        ...(index === 0 && WELCOME),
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
