// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlayIcon } from "@hugeicons/core-free-icons";
import { useNavigate } from "@tanstack/react-router";
import { type FC, Suspense, lazy, useState } from "react";

import { AnnouncementCard } from "@/components/announcement-card";
import { Backdrop, Icon } from "@/components/intro-dialog";
import balloon from "@/features/images/examples/balloon.webp";
import poppy from "@/features/images/examples/poppy.webp";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";

import { skipNews, useNewsLeft } from "./news-seen";

const CreateNewsDialog = lazy(() =>
  import("./create-news").then((module) => ({
    default: module.CreateNewsDialog,
  })),
);

const WAVE = [28, 52, 80, 44, 100, 66, 88, 40, 60, 30];

const SOUND =
  "radial-gradient(90% 60% at 20% 0%, #8fd6fb, transparent), radial-gradient(90% 65% at 90% 100%, #e486dc, transparent), radial-gradient(90% 70% at 10% 80%, #a77ef4, transparent), #7c8bf9";

const TILE =
  "absolute overflow-hidden rounded-[calc(14px*var(--ui-space-scale,1))] border-[2.5px] border-white bg-white shadow-[0_8px_20px_-6px_rgb(6_60_44/0.35),0_1px_3px_rgb(6_60_44/0.18)] transition-transform duration-300 ease-out motion-reduce:transition-none dark:border-[#e9efec]";
const SIDE =
  "top-[calc(23px*var(--ui-space-scale,1))] h-[calc(66px*var(--ui-space-scale,1))] w-[calc(54px*var(--ui-space-scale,1))]";

const Art: FC = () => (
  <span
    aria-hidden="true"
    className="absolute inset-y-0 end-0 block w-[calc(196px*var(--ui-space-scale,1))]"
  >
    <Backdrop
      art="card"
      className="[mask-image:linear-gradient(to_right,transparent,black_60%)]"
    />
    <span
      dir="ltr"
      className="absolute inset-y-0 end-[calc(36px*var(--ui-space-scale,1))] origin-right max-[25rem]:scale-80 w-[calc(142px*var(--ui-space-scale,1))]"
    >
      <span
        className={cn(
          TILE,
          SIDE,
          "left-0 flex -rotate-[9deg] items-center gap-[2px] pl-1.5 group-hover/card:-translate-x-1 group-hover/card:-rotate-[13deg]",
        )}
        style={{ background: SOUND }}
      >
        {WAVE.map((height, index) => (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: fixed bars
            key={index}
            style={{ height: `${height * 0.42}%` }}
            className="w-[2.5px] rounded-full bg-white"
          />
        ))}
      </span>
      <span
        className={cn(
          TILE,
          SIDE,
          "right-0 rotate-[9deg] group-hover/card:translate-x-1 group-hover/card:rotate-[13deg]",
        )}
      >
        <img
          src={balloon}
          alt=""
          draggable={false}
          className="size-full object-cover"
        />
        <span className="absolute right-1.5 bottom-1.5 flex size-4.5 items-center justify-center rounded-full bg-black/55 text-white">
          <Icon icon={PlayIcon} className="size-2.5 [&_path]:fill-current" />
        </span>
      </span>
      <span
        className={cn(
          TILE,
          "top-[calc(14px*var(--ui-space-scale,1))] left-1/2 h-[calc(80px*var(--ui-space-scale,1))] w-[calc(64px*var(--ui-space-scale,1))] -translate-x-1/2 group-hover/card:-translate-y-0.5",
        )}
      >
        <img
          src={poppy}
          alt=""
          draggable={false}
          className="size-full object-cover"
        />
      </span>
    </span>
  </span>
);

export const CreateAnnouncement: FC<{ className?: string }> = ({
  className,
}) => {
  const t = useT();
  const navigate = useNavigate();
  const left = useNewsLeft();
  const [open, setOpen] = useState(false);
  const [asked, setAsked] = useState(false);
  if (!left) return null;
  return (
    <>
      <AnnouncementCard
        title={t("composerModelPicker.announcement.createTitle")}
        art={<Art />}
        onOpen={() => {
          setAsked(true);
          setOpen(true);
        }}
        onDismiss={skipNews}
        className={className}
      />
      {asked && (
        <Suspense fallback={null}>
          <CreateNewsDialog
            first="images"
            open={open}
            onClose={() => setOpen(false)}
            finish="Open Create"
            onFinish={() => {
              setOpen(false);
              void navigate({ to: "/images" });
            }}
          />
        </Suspense>
      )}
    </>
  );
};
