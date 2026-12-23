// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";
import { publicAssetUrl } from "@/components/mascot-img";
import { cn } from "@/lib/utils";

const LOGOS: [RegExp, string][] = [
  [/\btelegram\b/i, "telegram"],
  [/\bslack\b/i, "slack"],
  [/\bdiscord\b/i, "discord"],
  [/\bg-?mail\b/i, "gmail"],
  [/\bgoogle calendar\b|\bgcal\b/i, "google-calendar"],
  [/\bgoogle (docs?|doc)\b/i, "google-docs"],
  [/\bgoogle sheets?\b/i, "google-sheets"],
  [/\bgoogle drive\b/i, "google-drive"],
  [/\bgithub\b|\bpull request\b|\bPR #?\d+/i, "github"],
  [/\bnotion\b/i, "notion"],
  [/\blinear\b/i, "linear"],
  [/\bstripe\b/i, "stripe"],
  [/\bdropbox\b/i, "dropbox"],
];
const BLACK = new Set(["github", "notion"]);
const EMOJI: [RegExp, string][] = [
  [/\bhugging ?face\b|\bgguf\b|\bmodels?\b/i, "🤗"],
  [/\be-?mails?\b|\binbox\b|\bmail\b/i, "📧"],
  [/\bremind|\balarm\b|\bwake\b/i, "⏰"],
  [/\bcalendar\b|\bmeeting|\bschedule|\bweekday|\bdate\b|\btoday\b/i, "📅"],
  [/\bnews\b|\breleases?\b|\bannounce/i, "🗞️"],
  [/\bbrief\b|\bmorning\b|\bdigest\b|\bsummar/i, "🌅"],
  [/\bweather\b|\bforecast\b/i, "🌤️"],
  [/\bprice|\bstock|\bcost|\bUS\$|\$\d|\bbudget\b/i, "💰"],
  [/\bpython\b|\bscript\b|\bcode\b|\bprint\(/i, "🐍"],
  [/\bterminal\b|\bcommand\b|\bshell\b|\bls\b/i, "💻"],
  [/\bdisk\b|\bfolder\b|\bfiles?\b|\bstorage\b/i, "📁"],
  [/\bsearch\b|\bfind\b|\blook up\b|\bseo\b|\baudit/i, "🔎"],
  [/\bweb\b|\bbrowse|\bsite\b|\burl\b|\bpage\b/i, "🌐"],
  [/\bdocs?\b|\bdocumentation\b|\bguide\b|\bread\b/i, "📚"],
  [/\btrain|\bfine-?tun|\blora\b/i, "🧪"],
  [/\bremember\b|\bprefer|\bmemory\b/i, "🧠"],
  [/\bhello\b|\bhi\b|\bhey\b/i, "👋"],
];

export function TopicIcon({ text, fallback, small }: { text: string; fallback: string; small?: boolean }): ReactElement {
  for (const [pattern, logo] of LOGOS) {
    if (pattern.test(text)) {
      return <img src={publicAssetUrl(`connector-logos/${logo}.svg`)} alt="" className={cn(small ? "mx-px size-4 shrink-0" : "size-5", BLACK.has(logo) && "dark:invert")} draggable={false} />;
    }
  }
  const emoji = EMOJI.find(([pattern]) => pattern.test(text))?.[1] ?? fallback;
  return (
    <span className={small ? "flex w-4.5 shrink-0 justify-center text-ui-15 leading-none" : "text-ui-20 leading-none"} aria-hidden={true}>
      {emoji}
    </span>
  );
}
