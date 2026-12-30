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

const WAVE = [34, 62, 100, 72, 46, 84, 38];

const SOUND =
  "radial-gradient(80% 66% at 14% 72%, #ffd08a, #ffd08abf 28%, #ffd08a66 54%, #ffd08a21 78%, transparent), radial-gradient(76% 90% at 94% 34%, #b86ada, #b86adabf 28%, #b86ada66 54%, #b86ada21 78%, transparent), radial-gradient(100% 84% at 52% 8%, #f7668c, #f7668cbf 28%, #f7668c66 54%, #f7668c21 78%, transparent), #fd8962";

const SHADOW = "shadow-[0_10px_24px_-8px_rgb(6_40_32/0.45)]";
const TILE = cn(
  SHADOW,
  "absolute inset-y-0 my-auto h-[calc(76px*var(--ui-space-scale,1))] w-[calc(64px*var(--ui-space-scale,1))] overflow-hidden rounded-[calc(16px*var(--ui-space-scale,1))] transition-transform duration-300 ease-out motion-reduce:transition-none",
);

const Art: FC = () => (
  <span
    aria-hidden="true"
    className="absolute inset-y-0 end-0 block w-[calc(260px*var(--ui-space-scale,1))] max-[28rem]:w-3/5"
  >
    <Backdrop
      art="card"
      className="[mask-image:linear-gradient(to_right,transparent,rgb(0_0_0/0.12)_22%,rgb(0_0_0/0.5)_50%,black_90%)]"
    />
    <span
      dir="ltr"
      className="absolute inset-y-0 end-[calc(38px*var(--ui-space-scale,1))] w-[calc(152px*var(--ui-space-scale,1))] origin-right max-[28rem]:end-[calc(20px*var(--ui-space-scale,1))] max-[28rem]:translate-y-[calc(11px*var(--ui-space-scale,1))] max-[28rem]:scale-75"
    >
      <span
        className={cn(
          TILE,
          "left-0 -rotate-8 group-hover/card:-rotate-10",
        )}
      >
        <img
          src={poppy}
          alt=""
          draggable={false}
          className="size-full object-cover"
        />
      </span>
      <span
        className={cn(
          TILE,
          "right-0 rotate-8 group-hover/card:rotate-10",
        )}
      >
        <img
          src={balloon}
          alt=""
          draggable={false}
          className="size-full object-cover object-[50%_70%]"
        />
        <span className="absolute right-1.5 bottom-1.5 flex size-4.5 items-center justify-center rounded-full bg-black/50 text-white">
          <Icon icon={PlayIcon} className="size-2.5 [&_path]:fill-current" />
        </span>
      </span>
      <span
        className={cn(
          SHADOW,
          "absolute inset-0 m-auto flex size-[calc(58px*var(--ui-space-scale,1))] items-center justify-center gap-[2.5px] rounded-full transition-transform duration-300 ease-out group-hover/card:scale-105 motion-reduce:transition-none",
        )}
        style={{ background: SOUND }}
      >
        {WAVE.map((height) => (
          <span
            key={height}
            style={{ height: `${height * 0.4}%` }}
            className="w-[2.5px] rounded-full bg-white"
          />
        ))}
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
        artRoom="pe-[calc(204px*var(--ui-space-scale,1))] max-[28rem]:pe-[calc(168px*var(--ui-space-scale,1))]"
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
            finish="Open Creative Studio"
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
