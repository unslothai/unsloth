# SPDX-License-Identifier: AGPL-3.0-only

import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
VOICE_TAB = REPO / "studio/frontend/src/features/settings/tabs/voice-tab.tsx"
SELECT = REPO / "studio/frontend/src/components/ui/select.tsx"


def test_voice_selects_grow_without_overflowing_the_dialog():
    source = VOICE_TAB.read_text(encoding = "utf-8")
    assert source.count('className="min-w-56 max-w-72"') == 6

    select_source = SELECT.read_text(encoding = "utf-8")
    assert (
        'import { SELECT_TRIGGER_CLASS } from "@/components/ui/select-trigger-class";'
        in select_source
    )
    trigger = select_source.split("<SelectPrimitive.Trigger", 1)[1].split(">", 1)[0]
    assert re.search(r"className=\{cn\(\s*SELECT_TRIGGER_CLASS,\s*className,?\s*\)\}", trigger)

    helper = SELECT.with_name("select-trigger-class.ts").read_text(encoding = "utf-8")
    classes = re.search(r'export const SELECT_TRIGGER_CLASS\s*=\s*"([^"]+)"', helper)
    assert classes is not None
    assert "*:data-[slot=select-value]:line-clamp-1" in classes.group(1).split()
