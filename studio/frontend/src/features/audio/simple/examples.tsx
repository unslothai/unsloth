// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowTurnBackwardIcon,
  Download01Icon,
  MoreHorizontalIcon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useMemo, useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

import type { Track } from "@/features/library/audio-playback";
import { PauseIcon } from "@/lib/media-control-icons";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { PlayIcon } from "@/lib/play-icon";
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
import type { SimpleTool } from "./jobs";
import {
  Cover,
  IconTile,
  LIST_HEAD,
  PlayMark,
  ROW,
  RowEnd,
  SOFT,
  SmallButton,
  Voice,
  usePlainArt,
} from "./look";
import { PartLane } from "./part-lane";
import { SONG, useSongExample } from "./song-example";
import { Wave } from "./wave";

const keepExample = async (src: string, title: string) => {
  try {
    const blob = await (await fetch(src)).blob();
    await downloadBlobStreaming(blob, `${title}${/\.\w+$/.exec(src.split("?")[0])?.[0] ?? ".mp3"}`);
  } catch (error) {
    if (!isDownloadCancelled(error)) toast.error(`Could not download ${title}`);
  }
};

const bundled = (id: string, name: string, src: string): Track => ({
  id: `example:${id}`,
  name,
  url: async () => src,
});

interface Example {
  id: string;
  title: string;
  line: string;
  src: string;
  art: ReactNode;
  use?: string;
}

type Take = readonly [
  title: string,
  line: string,
  src: string,
  voice?: string | null,
];

const pair = (
  id: string,
  one: Take,
  two: Take,
): Example[] =>
  [one, two].map(([title, line, src, voice = title], i) => ({
    id: `${id}-${i}`,
    title,
    line,
    src,
    art: <Voice name={voice} letter={false} size={44} />,
  }));

const EXAMPLES: Partial<Record<SimpleTool, readonly Example[]>> = {
  speak: SPEECH_EXAMPLES.map(({ id, title, text, src }) => ({
    id,
    title,
    line: text,
    src,
    art: <Voice name={title} letter={false} size={44} />,
    use: text,
  })),
  sounds: SOUND_EXAMPLES.map(({ id, title, text, src }) => ({
    id,
    title,
    line: text,
    src,
    art: <IconTile icon={VolumeHighIcon} seed={title} size={44} />,
    use: text,
  })),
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

export function Examples({
  tool,
  onUse,
}: { tool: SimpleTool; onUse: (text: string) => void }) {
  if (tool === "separate") return <Frame><SplitExample /></Frame>;
  if (tool === "music")
    return (
      <Frame>
        <ul>
          <SongRow onUse={onUse} />
        </ul>
      </Frame>
    );
  const examples = EXAMPLES[tool];
  if (!examples) return null;
  return (
    <Frame>
      <ul className="grid gap-0.5">
        {examples.map((example) => (
          <ExampleRow key={example.id} example={example} onUse={onUse} />
        ))}
      </ul>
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

function ExampleRow({
  example,
  onUse,
}: { example: Example; onUse: (text: string) => void }) {
  const { id, title, line, src, art, use } = example;
  const track = useMemo(() => bundled(id, title, src), [id, title, src]);
  const sound = useBlobSound(src);
  const play = useTrackPlay(track, sound?.seconds ?? null);
  return (
    <PlayRow
      title={title}
      line={line}
      art={art}
      playing={play.playing}
      loaded={play.loaded}
      length={sound?.seconds ?? null}
      onToggle={play.toggle}
      wave={
        <Wave
          sound={sound}
          length={sound?.seconds ?? null}
          loaded={play.loaded}
          playing={play.playing}
          height={26}
          name={title}
          onSeek={(seconds) =>
            play.playAt(sound?.seconds ? seconds / sound.seconds : 0)
          }
        />
      }
      onUse={use ? () => onUse(use) : undefined}
      src={src}
    />
  );
}

function PlayRow({
  title,
  line,
  art,
  playing,
  loaded,
  length,
  onToggle,
  wave,
  onUse,
  src,
}: {
  title: string;
  line: string;
  art: ReactNode;
  playing: boolean;
  loaded: boolean;
  length: number | null;
  onToggle: () => void;
  wave?: ReactNode;
  onUse?: () => void;
  src?: string;
}) {
  const [menu, setMenu] = useState(false);
  const plainArt = usePlainArt();
  return (
    <li className={cn(ROW, loaded && "bg-wash-5")}>
      <button
        type="button"
        onClick={onToggle}
        aria-label={`${playing ? "Pause" : "Play"} ${title}`}
        className="absolute inset-0 cursor-pointer rounded-[20px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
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
        <DropdownMenu open={menu} onOpenChange={setMenu}>
          <DropdownMenuTrigger asChild={true}>
            <SmallButton icon={MoreHorizontalIcon} label={`More for ${title}`} />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="create-menu w-48">
            <DropdownMenuItem onSelect={onToggle}>
              {playing ? (
                <HugeiconsIcon icon={PauseIcon} className="size-icon" />
              ) : (
                <PlayIcon className="size-icon" />
              )}
              {playing ? "Pause" : "Play"}
            </DropdownMenuItem>
            {onUse && (
              <DropdownMenuItem onSelect={onUse}>
                <HugeiconsIcon icon={ArrowTurnBackwardIcon} strokeWidth={1.75} className="size-icon" />
                Use this
              </DropdownMenuItem>
            )}
            {src && (
              <DropdownMenuItem onSelect={() => void keepExample(src, title)}>
                <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-icon" />
                Download
              </DropdownMenuItem>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      </RowEnd>
    </li>
  );
}

const SONG_LINE = "Slow synths, dusty drums, a warm bass";

function SongRow({ onUse }: { onUse: (text: string) => void }) {
  const sound = useBlobSound(SONG_PARTS[3].src);
  const play = useTrackPlay(SONG, sound?.seconds ?? null);
  return (
    <PlayRow
      title={SONG.name}
      line={SONG_LINE}
      onUse={() => onUse(SONG_LINE)}
      src={SONG_PARTS[0].src}
      art={<Cover seed={SONG.id} size={44} />}
      playing={play.playing}
      loaded={play.loaded}
      length={sound?.seconds ?? null}
      onToggle={play.toggle}
      wave={
        <Wave
          sound={sound}
          length={sound?.seconds ?? null}
          loaded={play.loaded}
          playing={play.playing}
          height={26}
          name={SONG.name}
          onSeek={(seconds) =>
            play.playAt(sound?.seconds ? seconds / sound.seconds : 0)
          }
        />
      }
    />
  );
}

function SplitExample() {
  const song = useSongExample();
  return (
    <div className="grid gap-1.5">
      <ul>
        <PlayRow
          title={SONG.name}
          line="Play it, then press a name to turn that part off"
          art={<Cover seed={SONG.id} size={44} />}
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
