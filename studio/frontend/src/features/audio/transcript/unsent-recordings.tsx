// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { SOFT, STRONG } from "../simple/look";
import { ThrowAway } from "../simple/source-box";
import { transcriptTitle } from "./transcript-document";
import type { LiveTranscript, UnsentRecording } from "./use-live-transcript";

export function UnsentRecordings({
  live: { unsent, sendAgain, letGo },
  disabled,
}: {
  live: LiveTranscript;
  disabled: boolean;
}) {
  const save = async (item: UnsentRecording) => {
    try {
      await downloadFile(item.blob, item.name, "audio/wav");
      letGo(item);
    } catch (error) {
      if (!isDownloadCancelled(error))
        toast.error("Could not save the recording.");
    }
  };
  return unsent.map((item) => (
    <div key={item.name} role="alert" className="grid gap-3 rounded-[20px] bg-wash-4 p-4">
      <p className="text-pretty text-ui-14 leading-snug">
        <b className="font-medium">{transcriptTitle(item.name)}</b> is not
        saved yet. {item.why}
      </p>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          disabled={disabled}
          onClick={() => void sendAgain(item)}
          className={STRONG}
        >
          Try again
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => void save(item)}
          className={SOFT}
        >
          Save it as a file
        </button>
        <ThrowAway
          since={null}
          disabled={disabled}
          onDrop={() => letGo(item)}
          className={SOFT}
        />
      </div>
    </div>
  ));
}
