
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowUpIcon } from "lucide-react";
import {
  DropdownMenuItem,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { AUDIO_WORKFLOWS, type AudioWorkflowId } from "../workflows";

export type ClipSendHandlers = Partial<Record<AudioWorkflowId, () => void>>;

export function SendToItems({ handlers }: { handlers: ClipSendHandlers }) {
  return AUDIO_WORKFLOWS.filter((tab) => handlers[tab.id]).map((tab) => (
    <DropdownMenuItem key={tab.id} onClick={handlers[tab.id]}>
      <HugeiconsIcon icon={tab.icon} strokeWidth={1.75} className="size-icon" />
      {tab.label}
    </DropdownMenuItem>
  ));
}

export function ClipSendToMenu({ handlers }: { handlers: ClipSendHandlers }) {
  if (!Object.values(handlers).some(Boolean)) return null;
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger>
        <ArrowUpIcon strokeWidth={1.75} className="size-icon" />
        Send to
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent>
        <SendToItems handlers={handlers} />
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}
