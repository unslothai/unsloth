// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Skeleton } from "@/components/ui/skeleton";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import type { ReactNode } from "react";
import type { TemplateAsk } from "../skill-templates";
import type { DraftedSkill } from "../utils/skill-draft";

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-1.5">
      <h3 className="text-xs font-medium text-muted-foreground">{title}</h3>
      {children}
    </section>
  );
}

const Lines = ({ widths }: { widths: readonly string[] }) => (
  <div className="flex flex-col gap-2.5 py-1" aria-hidden={true}>
    {widths.map((width) => <Skeleton key={width} className="h-3.5 rounded-full" style={{ width }} />)}
  </div>
);

/** A draft as something to read and agree with; the fields behind it are one click away. */
export function SkillPreview({ draft, writing, ask, answer, onAnswer }: {
  draft: DraftedSkill;
  writing: boolean;
  ask: TemplateAsk | null;
  answer: string;
  onAnswer: (answer: string) => void;
}) {
  const t = useT();
  // Markdown would run the lines of a pasted message together.
  const samples = answer.trim().replace(/\n/g, "  \n") || "...";
  const steps = ask ? draft.instructions.replace(ask.replaces, () => samples) : draft.instructions;
  return (
    <div className="flex min-w-0 flex-col gap-5" data-skill-preview="" aria-busy={writing}>
      {ask && (
        <div className="flex flex-col gap-2">
          <label htmlFor="skill-ask" className="text-sm font-medium">{ask.label}</label>
          <Textarea
            id="skill-ask" rows={3} value={answer} placeholder={ask.placeholder}
            onChange={(event) => onAnswer(event.target.value)} className="max-h-40 min-h-20 resize-none rounded-2xl px-3.5 py-2.5 text-sm"
          />
        </div>
      )}
      <Part title={t("skills.whenUsed")}>
        {draft.description && !(writing && !draft.instructions)
          ? <p className="text-sm leading-relaxed text-pretty [overflow-wrap:anywhere]">{draft.description}</p>
          : <Lines widths={["92%", "64%"]} />}
      </Part>
      <Part title={t("skills.whatItDoes")}>
        {steps ? (
          <MarkdownPreview
            markdown={steps} inert={true}
            className="max-h-none rounded-none border-0 bg-transparent p-0 text-ui-14 [&_:is(h1,h2,h3,h4)]:!mt-4 [&_:is(h1,h2,h3,h4)]:!mb-1 [&_:is(h1,h2,h3,h4)]:!text-ui-14 [&_:is(h1,h2,h3,h4)]:!font-medium"
          />
        ) : <Lines widths={["78%", "88%", "70%", "82%"]} />}
      </Part>
    </div>
  );
}
