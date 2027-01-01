// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { tidyDocument } from "../src/features/audio/story/story-blocks.ts";
import {
  type Story,
  type StoryChoices,
  readStory,
  storyWayFor,
} from "../src/features/audio/story/story-text.ts";
import { cpuNow } from "./helpers/cpu-clock.ts";

const said = (story: Story) =>
  story.chapters.flatMap(({ paragraphs }) =>
    paragraphs.flatMap(({ spans }) =>
      spans.flatMap(({ said, speaker, text }) =>
        said
          ? [`${story.cast.find(({ id }) => id === speaker)?.name}: ${text.replace(/^[\s"“”„«»‘’—-]+|[\s"“”«»’—-]+$/g, "")}`]
          : [],
      ),
    ),
  );
const lines = (text: string, choices?: StoryChoices) => said(readStory(text, choices));
const names = (text: string) => readStory(text).cast.map(({ name }) => name);
const shown = (story: Story) =>
  story.chapters.flatMap(({ paragraphs }) => paragraphs.map(({ spans }) => spans.map(({ text }) => text).join(""))).join("\n\n");

const LAMP = `The Lamp

The lighthouse keeper had one rule: never let the lamp go out.

“Morning, Walter,” said Iris. “Is the ferry running today?”

“Tide’s at half six,” Walter grumbled. “Mind the wet steps.”

By noon the harbour at Porthcawl had vanished. Iris rang the bell twice.`;

test("a split quote keeps its speaker, and the rest is the narrator's", () => {
  const story = readStory(LAMP);
  assert.equal(story.title, "The Lamp");
  assert.deepEqual(story.cast.map(({ name }) => name), ["Narrator", "Iris", "Walter"]);
  assert.deepEqual(said(story), [
    "Iris: Morning, Walter,",
    "Iris: Is the ferry running today?",
    "Walter: Tide’s at half six,",
    "Walter: Mind the wet steps.",
  ]);
  assert.equal(shown(story), LAMP);
});

test("untagged lines take turns between the last two speakers", () => {
  assert.deepEqual(
    lines(`"Did you hear that?" Iris asked.\n\n"Hear what?" said Walter.\n\n"The bell."\n\n"There is no bell."\n\n"There was."`),
    ["Iris: Did you hear that?", "Walter: Hear what?", "Iris: The bell.", "Walter: There is no bell.", "Iris: There was."],
  );
});

test("whoever is spoken to by name answers", () => {
  assert.deepEqual(lines(`"Morning, Walter," said Iris.\n\n"Is it?" he asked.`), ["Iris: Morning, Walter,", "Walter: Is it?"]);
});

test("a beat beside the quote names its speaker", () => {
  assert.deepEqual(lines(`"Go," said Iris.\n\nWalter put down the rope. "Not today."`), ["Iris: Go,", "Walter: Not today."]);
});

test("one person under several names is one voice", () => {
  assert.deepEqual(names(`"No," said Mr Walter.\n\n"Yes," said Walter.\n\n"No," said Walter Finch.`), ["Walter", "Narrator"]);
  assert.deepEqual(names(`"No," said Mr. Pugh.\n\n"Yes," said Mrs. Pugh.`), ["Mr Pugh", "Narrator", "Mrs Pugh"]);
});

test("people without a name are still somebody", () => {
  assert.deepEqual(
    lines(`"Where is it?" asked the old man.\n\n"In the shed," said the girl behind the counter.\n\n"Thank you," the old man said.`),
    ["The old man: Where is it?", "The girl: In the shed,", "The old man: Thank you,"],
  );
  assert.deepEqual(lines(`"Hello?"\n\n"Who is this?" said Iris.\n\n"Me."`), ["Someone: Hello?", "Iris: Who is this?", "Someone: Me."]);
  assert.deepEqual(lines(`"I can't stay," he said.\n\n"Then go," she said.\n\n"Fine."`), ["A man: I can't stay,", "A woman: Then go,", "A man: Fine."]);
});

test("words held up in quotes and titles are not speech", () => {
  assert.deepEqual(
    lines(`The so-called "expert" said nothing. She was reading "The Raven" and called it "a bird book," which it was not. The sign said "Closed." It was a 6" pipe.`),
    [],
  );
});

test("the storyteller's own lines stay with the narrator", () => {
  const story = readStory(`"Go home," I said.\n\n"Why?" asked Iris.`);
  assert.deepEqual(said(story), ["Narrator: Go home,", "Iris: Why?"]);
});

test("a quote left open goes on in the next paragraph", () => {
  assert.deepEqual(lines(`“It began in May,” said Iris. “It was warm.\n\n“Then June came.”\n\n“And then?” asked Walter.`), [
    "Iris: It began in May,",
    "Iris: It was warm.",
    "Iris: Then June came.",
    "Walter: And then?",
  ]);
});

test("other ways to write speech", () => {
  assert.deepEqual(lines(`„Guten Morgen“, sagte Iris. „Fährt die Fähre?“`), ["Iris: Guten Morgen", "Iris: Fährt die Fähre?"]);
  assert.deepEqual(lines(`«Buongiorno», disse Iris.`), ["Iris: Buongiorno"]);
  assert.deepEqual(lines(`‘Morning,’ said Iris. ‘It’s the boys’ boat.’`), ["Iris: Morning,", "Iris: It’s the boys’ boat."]);
  assert.deepEqual(lines(`— Morning, — said Iris. — Is it running?\n\n— No, — Walter answered.\n\n— Pity.`), [
    "Iris: Morning,",
    "Iris: Is it running?",
    "Walter: No,",
    "Iris: Pity.",
  ]);
  assert.deepEqual(names(`—Buenos días —dijo Iris—. ¿Está el barco?\n\n—No —respondió Walter.`), ["Iris", "Narrator", "Walter"]);
  assert.deepEqual(names(`— Bonjour, dit Iris. Le bateau est là ?\n\n— Non, répondit Walter.`), ["Iris", "Narrator", "Walter"]);
});

test("a script reads the lines and not the names", () => {
  const story = readStory("Iris: Morning, Walter.\nWalter (yawning): Tide's at half six.\nIRIS: Good.\nNarrator: They wait.");
  assert.equal(story.script, true);
  assert.deepEqual(story.cast.map(({ name }) => name), ["Iris", "Walter", "Narrator"]);
  assert.deepEqual(story.chapters[0].paragraphs[1].spans.map(({ text, speaker }) => [text, speaker]), [
    ["Walter (yawning): ", null],
    ["Tide's at half six.", "walter"],
  ]);
  assert.deepEqual(lines("IRIS. Morning, Walter.\n\nWALTER. Tide's at half six.\n\n(They wait.)"), ["Iris: Morning, Walter.", "Walter: Tide's at half six."]);
  assert.deepEqual(names("Speaker 1: Hello\nSpeaker 2: Hi\nSpeaker 1: Bye"), ["Speaker 1", "Speaker 2"]);
  assert.deepEqual(lines("Q: What is it?\nA: A lamp.\n\nQ: Is it new?\nA: Yes."), ["Q: What is it?", "A: A lamp.", "Q: Is it new?", "A: Yes."]);
  assert.deepEqual(names("INT. KITCHEN - NIGHT\n\nMAYA\nDid you hear that?\n\nLEO\nHear what?\n\nEXT. GARDEN - NIGHT\n\nMAYA\nNothing."), [
    "Narrator",
    "Maya",
    "Leo",
  ]);
  assert.equal(readStory("Note: remember the milk.\nThe shop shuts at six: go early.").script, false);
});

test("chapters by heading, by word and by number", () => {
  const titles = (text: string) => readStory(text).chapters.map(({ title }) => title);
  assert.deepEqual(titles("# Kites\n\n## One\n\nIt rained.\n\n## Two\n\nIt stopped."), ["One", "Two"]);
  assert.equal(readStory("# Kites\n\n## One\n\nIt rained.\n\n## Two\n\nIt stopped.").title, "Kites");
  assert.deepEqual(titles("CHAPTER ONE\nThe Rain\nIt rained until Friday that week.\nChapter 2\nIt stopped."), ["CHAPTER ONE: The Rain", "Chapter 2"]);
  assert.deepEqual(titles("1. The Storm\n\nIt was dark and the wind came in.\n\n2. The Calm\n\nIn the morning nothing was left."), ["1. The Storm", "2. The Calm"]);
  assert.deepEqual(titles("Chapter 1\n\nIt rained.\n\nChapter 2\n\nIt stopped.\n\nThe End"), ["Chapter 1", "Chapter 2"]);
  assert.deepEqual(titles("The Owl\n\nOnce there was an owl.\n\nThe End"), [null]);
  assert.deepEqual(titles("Tea\n\n1. Boil water\n2. Warm the teapot first\n3. Add one spoon of tea for each person\n4. Pour the boiling water over the leaves"), [null]);
  const caps = readStory("THE LITTLE OWL\n\nOnce there was an owl who slept at night.\n\nTHE BIG BADGER\n\nThe badger liked the dark.");
  assert.equal(caps.script, false);
  assert.ok(caps.chapters[0].paragraphs.every(({ spans }) => spans[0].speaker === "narrator"));
  assert.deepEqual(titles("Chapter 4 was the hardest to write.\n\nIt took a year."), [null]);
});

test("lines cut at a fixed width are one paragraph", () => {
  const story = readStory(
    "The tide went out further than anyone alive had ever seen it\ngo, and it stayed out for most of the day without a sound and\nnobody walked on it.\n\nThen it came back.",
  );
  assert.equal(story.chapters[0].paragraphs.length, 2);
});

test("a hand-made choice stays with its line through an edit, and turns follow it", () => {
  const text = `"One," said Iris.\n\n"Two."\n\n"Three."`;
  const line = readStory(text).chapters[0].paragraphs[1].spans[0];
  const choices = { [line.key]: "Old Tom" };
  assert.deepEqual(lines(text, choices), ["Iris: One,", "Old Tom: Two.", "Iris: Three."]);
  assert.deepEqual(lines(`It was cold.\n\n${text}`, choices).slice(1, 2), ["Old Tom: Two."]);
});

test("giving a line to somebody by a short name renames nobody", () => {
  const text = `“Hello,” somebody said.\n\n“Morning,” said Walter Finch.\n\n“Late again,” said Iris.`;
  const before = readStory(text);
  const finch = before.cast.find(({ name }) => name === "Walter Finch");
  assert.ok(finch);
  const [line] = before.chapters[0].paragraphs[0].spans.filter((span) => span.said);
  const after = readStory(text, { [line.key]: "Walter" });
  assert.ok(after.cast.some(({ id }) => id === finch.id));
  assert.equal(after.chapters[0].paragraphs[0].spans.find((span) => span.said)?.speaker, finch.id);
});

test("names that look like another word are still names", () => {
  assert.deepEqual(lines(`"Where?" asked Emily.\n\n"Here," said Billy.\n\n"I looked," said Molly quietly.\n\n"Hm," Sally said.`), [
    "Emily: Where?",
    "Billy: Here,",
    "Molly: I looked,",
    "Sally: Hm,",
  ]);
  assert.deepEqual(lines(`"Hello," said Ella.\n\n"I looked," Ella said.`), ["Ella: Hello,", "Ella: I looked,"]);
  assert.deepEqual(lines(`—Hola —dijo Marta.\n\n—Adiós —dijo ella.`), ["Marta: Hola", "Marta: Adiós"]);
  assert.deepEqual(names(`The dog was called "Rex." They called it "The Beast."\n\n"Sit," said Paul.`), ["Narrator", "Paul"]);
});

test("double quotes inside single ones do not end the talk", () => {
  assert.deepEqual(lines(`‘Where to?’ asked Beth.\n\n‘Home,’ said Carl. ‘Mum said “be back by six” so I’d better run.’\n\n‘Bye.’`), [
    "Beth: Where to?",
    "Carl: Home,",
    "Carl: Mum said “be back by six” so I’d better run.",
    "Beth: Bye.",
  ]);
  assert.deepEqual(lines(`“He said ‘no’ and ‘never’,” said Beth.\n\n'Twas dark. “Oh,” said Carl.`), ["Beth: He said ‘no’ and ‘never’,", "Carl: Oh,"]);
});

test("French with the subject after the verb, and Polish without one", () => {
  assert.deepEqual(lines("« Où vas-tu ? » demanda Paul.\n\n« À Paris », répondit-elle.\n\n— Bien, dit-il. On y va."), [
    "Paul: Où vas-tu ?",
    "A woman: À Paris",
    "Paul: Bien,",
    "Paul: On y va.",
  ]);
  assert.deepEqual(lines("— Idziesz? — zapytał Marek.\n\n— Nie — odpowiedziała Zofia. — Jestem zmęczona.\n\n— Szkoda — westchnął."), [
    "Marek: Idziesz?",
    "Zofia: Nie",
    "Zofia: Jestem zmęczona.",
    "Marek: Szkoda",
  ]);
});

test("guesses who is a woman and who is a man", () => {
  const { cast } = readStory(`"Go," said Sorrel. She was tired. Her boat was gone.\n\n"No," said Mr Quill.`);
  assert.deepEqual(cast.map(({ name, gender }) => [name, gender]), [["Sorrel", "f"], ["Narrator", null], ["Mr Quill", "m"]]);
});

test("offers the page for stories only", () => {
  for (const [text, wanted] of [
    ["hi there", false],
    ["Iris: hi\nWalter: hey", true],
    [`"Go," said Iris.`, true],
    [`The "best" lamp in town`, false],
    ["Note: buy milk", false],
    ["Read this slowly: it is good", false],
    ["word ".repeat(200), true],
  ] as const)
    assert.equal(storyWayFor(text) !== null, wanted, text.slice(0, 30));
});

test("routes scripts to podcast and narrative dialogue to story", () => {
  assert.equal(storyWayFor("Sam: Welcome back.\nMina: Good to be here."), "podcast");
  const longPodcast = Array.from(
    { length: 25 },
    (_, i) =>
      `${i % 2 ? "Mina" : "Sam"}: We are recording episode ten of our podcast right now.`,
  ).join("\n");
  assert.ok(longPodcast.length > 900);
  assert.equal(storyWayFor(longPodcast), "podcast");
  assert.equal(storyWayFor(`"Go," said Iris.\n"No," said Walter.`), "story");
  assert.equal(storyWayFor("word ".repeat(200)), "story");
  assert.equal(storyWayFor("hi there"), null);
  assert.equal(storyWayFor(`${longPodcast}\n`.repeat(10)), "podcast");
});

test("a book is read at once", () => {
  const book = Array.from({ length: 6000 }, (_, i) =>
    i % 2 ? `"And a reply to it, number ${i}."` : `"Line ${i} is here," said ${i % 4 ? "Iris" : "Walter"}. "It goes on for a while."`,
  ).join("\n\n");
  const started = cpuNow();
  assert.equal(readStory(book).cast.length, 3);
  assert.ok(cpuNow() - started < 2000);
});

test("documents lose the lines that belong to their pages", () => {
  assert.equal(tidyDocument("a.epub", "Kites\nChapter One\nIt rained.\n\nKites\nChapter Two\nIt stopped."), "Chapter One\nIt rained.\n\nChapter Two\nIt stopped.");
  assert.equal(tidyDocument("a.pdf", "It rained.\n12\n\nPage 13\nIt stopped."), "It rained.\n\nIt stopped.");
  assert.equal(tidyDocument("a.txt", "One\r\n\r\n12\r\n"), "One\n\n12");
});
