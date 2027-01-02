// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowTurnBackwardIcon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useMemo, useState } from "react";

import { GalleryItemMenu } from "@/components/gallery-item-menu";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { useCreateView } from "@/features/create/create-store";
import {
  keptExamples,
  markExamples,
  removeExamples,
  useLoadedExampleMarks,
} from "@/features/create/example-marks";
import {
  type Track,
  stopLibraryAudioOf,
} from "@/features/library/audio-playback";
import { PauseIcon } from "@/lib/media-control-icons";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { PlayIcon } from "@/lib/play-icon";
import { extended, toggled } from "@/lib/strip-selection";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { formatSeconds } from "../components/waveform-peaks";
import {
  CLEAN_EXAMPLE,
  EDIT_EXAMPLE,
  SONG_PARTS,
  SOUND_EXAMPLES,
  SPEECH_EXAMPLES,
  VOICE_EXAMPLE,
} from "../examples";
import { useTrackPlay } from "../records/record-page";
import { useBlobSound } from "../records/record-sound";
import { stemLabel } from "../separation-stems";
import {
  ArtPlay,
  Cover,
  IconTile,
  LIST_HEAD,
  MENU_BUTTON,
  PlayMark,
  ROW,
  RowEnd,
  RowTick,
  SOFT,
  Voice,
  usePlainArt,
} from "./look";
import { PartLane } from "./part-lane";
import { SONG, useSongExample } from "./song-example";
import type { PageTool } from "./tools";
import { Wave } from "./wave";

export interface Example {
  id: string;
  group: string;
  title: string;
  line: string;
  art: ReactNode;
  track: Track;
  src: string;
  files: readonly { name: string; src: string }[];
  use?: string;
}

const example = (
  id: string,
  title: string,
  line: string,
  src: string,
  art: ReactNode,
  more: Partial<Example> = {},
): Example => ({
  id: `audio-${id}`,
  group: id,
  title,
  line,
  src,
  art,
  track: { id: `example:${id}`, name: title, url: async () => src },
  files: [{ name: title, src }],
  ...more,
});

type Take = readonly [
  title: string,
  line: string,
  src: string,
  voice?: string | null,
];

const pair = (group: string, one: Take, two: Take): Example[] =>
  [one, two].map(([title, line, src, voice = title], i) =>
    example(
      `${group}-${i}`,
      title,
      line,
      src,
      <Voice name={voice} letter={false} size={44} />,
      { group },
    ),
  );

const SONG_LINE = "Uplifting big band swing, bright brass";
const song = (id: string, line: string, use?: string) =>
  example(
    id,
    SONG.name,
    line,
    SONG_PARTS[3].src,
    <Cover seed={SONG.id} size={44} />,
    {
      track: SONG,
      files: SONG_PARTS.map((part) => ({
        name: `${SONG.name} - ${stemLabel(part.id)}`,
        src: part.src,
      })),
      use,
    },
  );

const EXAMPLES: Partial<Record<PageTool, readonly Example[]>> = {
  speak: SPEECH_EXAMPLES.map(({ id, title, text, src }) =>
    example(id, title, text, src, <Voice name={title} letter={false} size={44} />, {
      use: text,
    }),
  ),
  sounds: SOUND_EXAMPLES.map(({ id, title, text, src }) =>
    example(id, title, text, src, <IconTile icon={VolumeHighIcon} seed={title} size={44} />, {
      use: text,
    }),
  ),
  music: [song("song", SONG_LINE, SONG_LINE)],
  separate: [song("split", "Play it, then press a name to turn that part off")],
  edit: pair(
    "edit",
    ["Before", EDIT_EXAMPLE.before.text, EDIT_EXAMPLE.before.src, "one voice"],
    ["After", EDIT_EXAMPLE.after.text, EDIT_EXAMPLE.after.src, "one voice"],
  ),
  convert: pair(
    "convert",
    ["One voice", "Reading a line", VOICE_EXAMPLE.before],
    ["Another voice", "The same line", VOICE_EXAMPLE.after],
  ),
  clean: pair(
    "clean",
    ["With the noise", "A fan and traffic over a voice", CLEAN_EXAMPLE.before, null],
    ["Without it", "Only the voice", CLEAN_EXAMPLE.after],
  ),
};

const NONE: readonly Example[] = [];

export function useExamples(tool: PageTool, wanted: boolean) {
  const all = (wanted && EXAMPLES[tool]) || NONE;
  const { marks, loaded } = useLoadedExampleMarks(all.length > 0);
  return useMemo(() => {
    const kept = loaded ? keptExamples(all, marks) : NONE;
    return { examples: kept, removed: loaded && kept.length === 0 ? all : NONE };
  }, [all, marks, loaded]);
}

export const exampleKey = ({ group }: Example) => `example:${group}`;
export const exampleKeys = (examples: readonly Example[]) => [
  ...new Set(examples.map(exampleKey)),
];

export async function downloadExamples(examples: readonly Example[]) {
  for (const { name, src } of examples.flatMap(({ files }) => files)) {
    try {
      const blob = await (await fetch(src)).blob();
      await downloadBlobStreaming(blob, `${name}${/\.\w+$/.exec(src.split("?")[0])?.[0] ?? ".mp3"}`);
    } catch (error) {
      if (isDownloadCancelled(error)) return;
      toast.error(`Could not download ${name}`);
    }
  }
}

export function deleteExamples(examples: readonly Example[]) {
  stopLibraryAudioOf(examples.map(({ track }) => track.id));
  void removeExamples(examples.map(({ id }) => id), "clip");
}

export function Examples({
  examples,
  removed,
  onUse,
}: {
  examples: readonly Example[];
  removed: readonly Example[];
  onUse: (text: string) => void;
}) {
  const picked = useCreateView((state) => state.picked);
  const setPicked = useCreateView((state) => state.setPicked);
  if (removed.length > 0)
    return (
      <div className="flex justify-center">
        <button
          type="button"
          onClick={() =>
            void markExamples(Object.fromEntries(removed.map(({ id }) => [id, null])))
          }
          className={SOFT}
        >
          Bring back the examples
        </button>
      </div>
    );
  if (examples.length === 0) return null;
  const rowOf = (one: Example) => {
    const key = exampleKey(one);
    return {
      example: one,
      ticked: picked.on ? picked.ids.has(key) : null,
      onTick: (range: boolean) =>
        setPicked(
          range
            ? extended(picked, key, exampleKeys(examples), null)
            : toggled(picked, key),
        ),
      onDelete: () =>
        deleteExamples(examples.filter(({ group }) => group === one.group)),
    };
  };
  return (
    <Frame>
      {examples[0].group === "split" ? (
        <SplitExample {...rowOf(examples[0])} />
      ) : (
        <ul className="grid gap-0.5">
          {examples.map((one) => (
            <ExampleRow key={one.id} {...rowOf(one)} onUse={onUse} />
          ))}
        </ul>
      )}
    </Frame>
  );
}

function Frame({ children }: { children: ReactNode }) {
  return (
    <section aria-label="Examples" className="grid gap-1">
      <h2 className={LIST_HEAD}>
        Hear what it can do
      </h2>
      {children}
    </section>
  );
}

interface RowProps {
  example: Example;
  ticked: boolean | null;
  onTick: (range: boolean) => void;
  onDelete: () => void;
}

function ExampleRow({
  onUse,
  ...row
}: RowProps & { onUse: (text: string) => void }) {
  const { title, track, src, use } = row.example;
  const sound = useBlobSound(src);
  const length = sound?.seconds ?? null;
  const play = useTrackPlay(track, length);
  return (
    <PlayRow
      {...row}
      playing={play.playing}
      loaded={play.loaded}
      length={length}
      onToggle={play.toggle}
      wave={
        <Wave
          sound={sound}
          length={length}
          loaded={play.loaded}
          playing={play.playing}
          height={26}
          name={title}
          onSeek={(seconds) => play.playAt(length ? seconds / length : 0)}
        />
      }
      onUse={use ? () => onUse(use) : undefined}
    />
  );
}

function PlayRow({
  example: one,
  ticked,
  onTick,
  onDelete,
  playing,
  loaded,
  length,
  onToggle,
  wave,
  onUse,
}: RowProps & {
  playing: boolean;
  loaded: boolean;
  length: number | null;
  onToggle: () => void;
  wave?: ReactNode;
  onUse?: () => void;
}) {
  const { title, line, art } = one;
  const [menu, setMenu] = useState(false);
  const plainArt = usePlainArt();
  return (
    <li
      className={cn(ROW, (loaded || menu || ticked) && "bg-wash-5")}
      onContextMenu={(event) => {
        event.preventDefault();
        if (ticked === null) setMenu(true);
      }}
    >
      <button
        type="button"
        {...(ticked === null
          ? { onClick: onToggle, "aria-label": `${playing ? "Pause" : "Play"} ${title}` }
          : {
              "aria-pressed": ticked,
              onClick: (event) => onTick(event.shiftKey),
              "aria-label": `Select ${title}`,
            })}
        className="absolute inset-0 cursor-pointer rounded-[20px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
      {ticked === null ? (
        <span className="pointer-events-none relative grid place-items-center">
          {art}
          <PlayMark
            playing={playing}
            className={cn(
              "group-hover/row:opacity-100",
              !plainArt && "pointer-coarse:opacity-100",
              playing ? "opacity-100" : "opacity-0",
            )}
          />
        </span>
      ) : (
        <>
          <RowTick ticked={ticked} />
          <ArtPlay playing={playing} title={title} shows={!plainArt} onClick={onToggle}>
            {art}
          </ArtPlay>
        </>
      )}
      <span className="pointer-events-none grid min-w-0 flex-1 gap-0.5">
        <span className="truncate text-ui-15 font-medium">{title}</span>
        <span className="truncate text-ui-13 text-muted-foreground">{line}</span>
      </span>
      {wave && (
        <span className="relative w-[36%] shrink-0 @max-[36rem]/list:hidden">{wave}</span>
      )}
      <RowEnd
        says={formatSeconds(length)}
        held={menu}
        off={ticked !== null}
        className="min-w-10"
        quick={
          onUse && (
            <button
              type="button"
              onClick={onUse}
              className={cn(SOFT, "h-8 text-ui-13")}
            >
              Use this
            </button>
          )
        }
      >
        <span className="flex [&>span]:opacity-100!">
          <GalleryItemMenu
            variant="overlay"
            noun="clip"
            open={menu}
            onOpenChange={setMenu}
            className={MENU_BUTTON}
            onDownload={() => void downloadExamples([one])}
            onDelete={onDelete}
            leadingItems={
              <>
                <DropdownMenuItem onClick={onToggle}>
                  {playing ? (
                    <HugeiconsIcon icon={PauseIcon} className="size-icon" />
                  ) : (
                    <PlayIcon className="size-icon" />
                  )}
                  {playing ? "Pause" : "Play"}
                </DropdownMenuItem>
                {onUse && (
                  <DropdownMenuItem onClick={onUse}>
                    <HugeiconsIcon icon={ArrowTurnBackwardIcon} strokeWidth={1.75} className="size-icon" />
                    Use this
                  </DropdownMenuItem>
                )}
              </>
            }
          />
        </span>
      </RowEnd>
    </li>
  );
}

function SplitExample(row: RowProps) {
  const song = useSongExample();
  return (
    <div className="grid gap-1.5">
      <ul>
        <PlayRow
          {...row}
          playing={song.playing}
          loaded={song.loaded}
          length={song.sound?.seconds ?? null}
          onToggle={song.toggle}
        />
      </ul>
      <ul className="grid gap-1.5" aria-label="Parts">
        {song.parts.map((part) => (
          <PartLane
            key={part.id}
            name={stemLabel(part.id)}
            sound={part.sound}
            length={part.sound?.seconds ?? null}
            off={part.muted}
            loaded={song.loaded}
            playing={song.playing}
            onToggle={() => {
              if (!song.loaded) song.toggle();
              song.togglePart(part.id);
            }}
            onSeek={(seconds) =>
              song.playAt(part.sound?.seconds ? seconds / part.sound.seconds : 0)
            }
          />
        ))}
      </ul>
    </div>
  );
}
