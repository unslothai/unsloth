// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useEffect, useRef, useState } from "react";

import { Slider } from "@/components/ui/slider";
import type { LibraryItem } from "@/features/library/api";
import { playTrack, stopLibraryAudio } from "@/features/library/audio-playback";
import { useLibraryStore } from "@/features/library/store";
import { toast } from "@/lib/toast";
import { formatSeconds } from "../components/waveform-peaks";
import { Pick, SOFT, STRONG } from "../simple/look";
import {
  type Background,
  type SoundChange,
  type SoundEffect,
  changeSound,
  previewSound,
} from "./sound-tools-api";

export type RangeTool = "redo" | "sound";

const EFFECTS: { id: SoundEffect; label: string }[] = [
  { id: "phone", label: "Phone" },
  { id: "radio", label: "Radio" },
  { id: "warm", label: "Warm" },
  { id: "room", label: "Room" },
  { id: "hall", label: "Hall" },
  { id: "far", label: "Far away" },
];
const BACKGROUNDS: { id: Background; label: string }[] = [
  { id: "rain", label: "Rain" },
  { id: "cafe", label: "Café" },
  { id: "hum", label: "Room hum" },
];
const LEAST_S = 0.3;

const message = (error: unknown) =>
  error instanceof Error ? error.message : String(error);

function Row({ title, children }: { title: string; children: ReactNode }) {
  return (
    <fieldset className="grid min-w-0 gap-2.5">
      <legend className="mb-2.5 text-ui-14 font-medium">{title}</legend>
      {children}
    </fieldset>
  );
}

export function RangePanel({
  tool,
  item,
  length,
  pick,
  onPick,
  onClose,
  onMade,
  onRedo,
}: {
  tool: RangeTool;
  item: LibraryItem;
  length: number;
  pick: readonly [number, number];
  onPick: (pick: readonly [number, number]) => void;
  onClose: () => void;
  onMade: (id: string) => void;
  onRedo?: (range: { start_s: number; end_s: number }) => void;
}) {
  const [effect, setEffect] = useState<SoundEffect | null>(null);
  const [amount, setAmount] = useState(0.6);
  const [background, setBackground] = useState<Background | null>(null);
  const [level, setLevel] = useState(0.35);
  const [fade, setFade] = useState(false);
  const [busy, setBusy] = useState<"listen" | "save" | null>(null);
  const heard = useRef<string | null>(null);
  const open = useRef(true);
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
    };
  }, []);
  const previewId = `preview:${item.id}`;
  // biome-ignore lint/correctness/useExhaustiveDependencies: once per opening
  useEffect(() => {
    onPick(tool === "sound" ? [0, 1] : [0.3, 0.45]);
    return () => {
      if (!heard.current) return;
      stopLibraryAudio();
      URL.revokeObjectURL(heard.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tool]);
  const from = pick[0] * length;
  const to = pick[1] * length;
  const id = item.id.slice("audio:".length);
  const trimmed = pick[0] > 0.001 || pick[1] < 0.999;
  const changed = trimmed || effect !== null || background !== null || fade;
  const change = (): SoundChange => ({
    ...(trimmed ? { start_s: from, end_s: to } : {}),
    ...(fade
      ? {
          fade_in_s: Math.min(1, length / 6),
          fade_out_s: Math.min(1.5, length / 5),
        }
      : {}),
    ...(effect ? { effect, amount } : {}),
    ...(background ? { background, background_level: level } : {}),
  });
  const listen = async () => {
    setBusy("listen");
    try {
      const sound = await previewSound(id, change());
      if (!open.current) return;
      const url = URL.createObjectURL(sound);
      if (heard.current) URL.revokeObjectURL(heard.current);
      heard.current = url;
      stopLibraryAudio();
      void playTrack({ id: previewId, name: "Preview", url: async () => url });
    } catch (error) {
      toast.error("Could not play the change", { description: message(error) });
    } finally {
      setBusy(null);
    }
  };
  const save = async () => {
    setBusy("save");
    try {
      const made = await changeSound(id, change());
      await useLibraryStore.getState().refresh();
      if (!open.current) return;
      onClose();
      onMade(`audio:${made.id}`);
    } catch (error) {
      toast.error("Could not save the change", { description: message(error) });
    } finally {
      setBusy(null);
    }
  };
  return (
    <div className="grid gap-6">
      <Row title={tool === "redo" ? "Which part should change?" : "Keep"}>
        <p className="text-ui-13 leading-snug text-muted-foreground">
          Drag the two ends of the wave, or move them here.
        </p>
        <Slider
          aria-label="Part of the clip"
          min={0}
          max={Math.max(LEAST_S, length)}
          step={0.1}
          value={[from, to]}
          onValueChange={([a, b]) =>
            b - a >= LEAST_S && onPick([a / length, b / length])
          }
          className="my-1"
        />
        <p className="text-ui-14 tabular-nums">
          {formatSeconds(from)} to {formatSeconds(to)}
        </p>
        {tool === "sound" && (
          <div>
            <Pick on={fade} onClick={() => setFade(!fade)}>
              Fade in and out
            </Pick>
          </div>
        )}
      </Row>
      {tool === "sound" && (
        <>
          <Row title="Make it sound like">
            <div className="flex flex-wrap gap-2">
              {EFFECTS.map(({ id: one, label }) => (
                <Pick
                  key={one}
                  on={effect === one}
                  onClick={() => setEffect(effect === one ? null : one)}
                >
                  {label}
                </Pick>
              ))}
            </div>
            {effect && (
              <div className="mt-1 flex max-w-80 items-center gap-4 text-ui-13 text-muted-foreground">
                <span aria-hidden={true} className="shrink-0">
                  How much
                </span>
                <Slider
                  aria-label="How much"
                  min={0.1}
                  max={1}
                  step={0.05}
                  value={[amount]}
                  onValueChange={([next]) => setAmount(next)}
                />
              </div>
            )}
          </Row>
          <Row title="In the background">
            <div className="flex flex-wrap gap-2">
              {BACKGROUNDS.map(({ id: one, label }) => (
                <Pick
                  key={one}
                  on={background === one}
                  onClick={() => setBackground(background === one ? null : one)}
                >
                  {label}
                </Pick>
              ))}
            </div>
            {background && (
              <div className="mt-1 flex max-w-80 items-center gap-4 text-ui-13 text-muted-foreground">
                <span aria-hidden={true} className="shrink-0">
                  How loud
                </span>
                <Slider
                  aria-label="How loud"
                  min={0.05}
                  max={1}
                  step={0.05}
                  value={[level]}
                  onValueChange={([next]) => setLevel(next)}
                />
              </div>
            )}
          </Row>
        </>
      )}
      <div className="flex flex-wrap gap-2">
        {tool === "redo" ? (
          <button
            type="button"
            className={STRONG}
            disabled={!onRedo}
            onClick={() => onRedo?.({ start_s: from, end_s: to })}
          >
            Redo this part
          </button>
        ) : (
          <>
            <button
              type="button"
              className={STRONG}
              disabled={!changed || busy !== null}
              onClick={() => void save()}
            >
              {busy === "save" ? "Saving…" : "Save as a new clip"}
            </button>
            <button
              type="button"
              className={SOFT}
              disabled={!changed || busy !== null}
              onClick={() => void listen()}
            >
              {busy === "listen" ? "Getting ready…" : "Listen"}
            </button>
          </>
        )}
        <button type="button" onClick={onClose} className={SOFT}>
          Cancel
        </button>
      </div>
      {tool === "redo" && !onRedo && (
        <p className="text-ui-13 leading-snug text-muted-foreground">
          The loaded model can't redo one part. ACE-Step can: pick it in Music,
          then come back here.
        </p>
      )}
    </div>
  );
}
