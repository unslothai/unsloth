// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useState } from "react";

import {
  PanelGroup,
  PanelRow,
  PanelSelect,
  PanelSwitch,
} from "@/features/create";
import {
  SPEEDS,
  setPlaybackRate,
  usePlayback,
} from "@/features/library/audio-playback";
import { cn } from "@/lib/utils";
import { usePlayWhenReady } from "../records/when-ready";
import { SOFT } from "../simple/look";
import { useSpeechTakes } from "../takes";
import { PronunciationsDialog } from "./pronunciations";

export function ListeningSettings({ spoken }: { spoken: boolean }) {
  const play = usePlayWhenReady();
  const takes = useSpeechTakes();
  const { rate } = usePlayback();
  const [words, setWords] = useState(false);
  return (
    <PanelGroup title="Listening">
      <PanelSwitch
        label="Play when ready"
        hint="A new clip starts by itself."
        checked={play.on}
        onChange={play.set}
      />
      <PanelSelect
        label="Playing speed"
        value={String(rate)}
        options={SPEEDS.map((speed) => [
          String(speed),
          speed === 1 ? "Normal" : `${speed}×`,
        ])}
        onChange={(speed) => setPlaybackRate(Number(speed))}
      />
      {spoken && (
        <>
          <PanelSwitch
            label="Make two takes"
            hint="Says each line twice, so you can keep the better one."
            checked={takes.two}
            onChange={takes.set}
          />
          <PanelRow
            label="Say words right"
            hint="Names and places the voices get wrong."
          >
            <button
              type="button"
              onClick={() => setWords(true)}
              className={cn(SOFT, "h-8 text-ui-13")}
            >
              Teach it
            </button>
          </PanelRow>
          <PronunciationsDialog open={words} onOpenChange={setWords} />
        </>
      )}
    </PanelGroup>
  );
}
