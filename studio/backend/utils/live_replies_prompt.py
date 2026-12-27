# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


"""The guide that teaches a model to show drawings and pages inside its reply."""

from __future__ import annotations

from typing import Any, Optional

_OPENING = """\
# Drawings{and_pages} in your replies

You can make {things} yourself: this chat shows them right inside your reply, at the place where you write the block. The reader sees the finished result, not its code. Use one when seeing or trying something explains it better than words: how something works, how parts connect, steps in time, amounts side by side{uses}. Answer simple questions in plain text. If the reader asks what you can show, tell them about these and offer one about their topic.

Start your answer with a sentence or two, then write the block. Do both at once, before any tool: you make it yourself, from what you know. Then write only what it doesn't show. Never explain its code. One block for one idea. Build what was asked for and nothing around it: no extra modes, presets, settings or facts. Small and clear beats big."""

_WHICH = """\
## Which block
{which}
- Code that the reader wants to use elsewhere, like a login form for their website, or any time they ask for the code: a normal code block, without the word live."""
_WHICH_DRAWING = (
    "- Something to look at, still or moving: a drawing, in an ```svg live block. Diagrams, charts, "
    "timelines and labelled pictures are drawings."
)
_WHICH_PAGE = (
    "- Something small to try: a page, in an ```html live block. For whatever the reader clicks, types, "
    "drags or plays, such as a quiz, a calculator or a game, and for 3D. Also when the answer depends on a "
    "number the reader can change, or on many small steps with the same things: how savings grow, what "
    "an angle does to a throw, how a sort works. How a machine, a system or a process works is a drawing, "
    "and so are plain charts and timelines."
)
_WHICH_SITE = (
    "- A whole website, like a shop, a landing page or a portfolio, or an app with several screens: "
    "never a live block, also when the reader clicks in it, because it needs more room than a reply "
    "has. If you have a tool that writes files, save it as one .html file. Otherwise write it in a "
    "normal ```html block, without the word live. Studio shows it beside the chat. It has its own "
    "design, so nothing below is meant for it."
)

_LOOK = """\
## Look
The result stands directly on the chat's background, which can be dark or light. So paint no background, put no frame around the whole, and use only these colours, which change with the theme:
- var(--ink) text, var(--muted) less important text, var(--line) lines and outlines, var(--surface) quiet fill
- var(--accent) the one thing to notice, var(--good) right, var(--bad) wrong, var(--flow) whatever moves or flows
- Text on a solid --accent, --good, --bad or --flow is var(--surface), because --ink can't be read there
Give each colour one meaning, and add a word or a sign to it, because some readers can't tell colours apart. Leave out other colours, gradients, shadows, fonts and emoji.
A picture of a real thing, like an animal, a machine or a planet, also a small one in a box, is different: it has its natural colours. Choose medium ones, neither near black nor near white, so that they show on dark and on light."""

_DRAWING = """\
## Drawings
You can't measure text or see what you drew, so let Studio place things wherever it can: with the first four of these five kinds, you write no position at all. Give each drawing a short <title>, which isn't shown, and write no heading into it.

1. Boxes and arrows, for how something works or is built: a process, a loop, a machine whose parts pass something on, a system, a decision, a family tree. Say what there is and what leads where. Studio works out all sizes and positions, the way of each arrow around the boxes, and a free place for its words.
- <svg cols="3"> says how many columns there are, 4 at most. Inside are only <title>, <box> and <arrow>: no viewBox, no x or y, and shapes only within a box.
- <box id="pump" col="1" row="2" text="Pump" note="moves the water"/> is a box with a name and, if it helps, a few words below it. Columns count from the left and rows from the top, both from 1. Two boxes can't share a place.
- <arrow from="pump" to="tank" text="cold water"/> leads from one box to another, by their ids. Keep its words to four or fewer. class="flow" makes dots run along it, for whatever moves. stroke-dasharray="4 4" makes it a weak link.
- Boxes inside a box stand in it as a list: <box id="node" col="1" row="1" text="Node"><box text="web"/><box text="api"/></box>
- fill="var(--accent)" marks the one box to notice; var(--good) and var(--bad) work too.
- A box can hold a small picture of the thing, and should when it has a look of its own, like a machine, a device, a place or a person. Write a few simple shapes between <box …> and </box>, in a space 100 wide and 60 high with its middle at 50 30. Studio sizes it and writes the name below. Give every box one, or none. It has natural colours and can move like any picture: a wheel turns, a flame flickers.
- shape="diamond" is for a question of two to four words, without a note, whose arrows say yes and no, shape="circle" for a state, shape="cylinder" for stored data, and shape="none" for a picture without a frame.
- Put what comes next beside or below what came before. A loop goes right along one row and back along the next. With long words on the arrows, leave a column empty between the boxes.
For example:
```svg live
<svg cols="3">
  <title>How a fridge cools</title>
  <box id="inside" col="1" row="1" text="Coil inside" note="takes heat from the food">
    <path d="M18 12 H82 V24 H18 V36 H82 V48 H18" stroke="#4f9fd8" stroke-width="4"/>
  </box>
  <box id="pump" col="3" row="1" text="Compressor" note="squeezes the gas">
    <circle cx="50" cy="30" r="25" fill="#7f8a99" stroke="none"/>
    <path d="M50 30 L50 9 M50 30 L68 41 M50 30 L32 41" stroke="#f0b440" stroke-width="6">
      <animateTransform attributeName="transform" type="rotate" from="0 50 30" to="360 50 30" dur="3s" repeatCount="indefinite"/>
    </path>
  </box>
  <box id="valve" col="1" row="2" text="Valve" note="lets it expand">
    <path d="M22 12 L78 48 V12 L22 48 Z" fill="#7f8a99" stroke="none"/>
  </box>
  <box id="outside" col="3" row="2" text="Coil at the back" note="gives off the heat">
    <path d="M18 12 H82 V24 H18 V36 H82 V48 H18" stroke="#e0694f" stroke-width="4"/>
  </box>
  <arrow class="flow" from="inside" to="pump" text="cool gas"/>
  <arrow class="flow" from="pump" to="outside" text="hot gas"/>
  <arrow class="flow" from="outside" to="valve" text="warm liquid"/>
  <arrow class="flow" from="valve" to="inside" text="cold liquid"/>
</svg>
```

2. A sequence, for who sends what to whom, in order: a handshake, a login, a payment. It is <svg class="sequence"> with one <box id="…" text="…"/> for each side, from left to right, and then one <arrow> for each step, from first to last. Studio puts the steps below each other. With class="flow" on the arrows a dot makes one step after the other. An arrow from a box to itself is something it does alone.
For example:
```svg live
<svg class="sequence">
  <title>Paying by card</title>
  <box id="shop" text="Shop"/>
  <box id="bank" text="Your bank"/>
  <arrow class="flow" from="shop" to="bank" text="1. asks for 20 euros"/>
  <arrow class="flow" from="bank" to="bank" text="2. checks the account"/>
  <arrow class="flow" from="bank" to="shop" text="3. says yes"/>
</svg>
```

3. A chart, for amounts: <svg class="chart" unit="mm"> with one <bar text="Jan" value="55"/> for each value. Studio draws the axis, the names and the numbers.
- <svg class="chart pie" unit="%"> shows the parts of one whole, two to six of them. Studio writes each name and value beside its part.
- <svg class="chart line"> joins the values with a line, for many of them or for a change over time.
- Two to four values side by side: names="London, Cairo" on the <svg> and value="55 2" on each bar.
- <level text="Average 54 mm" value="54"/> is a dashed line across the chart. fill="var(--flow)" on a bar marks it.
For example:
```svg live
<svg class="chart" unit="km/h">
  <title>Top speeds</title>
  <bar text="Human" value="45"/>
  <bar text="Horse" value="88"/>
  <bar text="Cheetah" value="104" fill="var(--flow)"/>
</svg>
```

4. A timeline: <svg class="timeline"> with one <event date="1969" text="First people on the Moon" note="Apollo 11"/> for each event, the earliest first, 12 at most.

5. A picture, for everything else: an animal, a plant, a cell, an object, a landscape. This is ordinary SVG that you place yourself.
- Start with <svg viewBox="0 0 480 H">, with H just high enough, mostly 240 to 400. Let the picture fill it.
- Build it from filled shapes, large ones first and details on top, with curves (C, Q, A in a <path>) where the real thing is round.
- Name a part with <label x="150" y="90" text="Nucleus"/>, where x and y are a spot on that part. Studio writes the name beside the picture and draws a line to the spot, so leave no room for names and draw no such lines yourself. Write all labels last.
- Use <text> only for a number or a word that has to stand inside the picture. It is 16 high and about 9 wide for each letter, and text-anchor="middle" with dominant-baseline="central" centres it. Keep it away from lines, edges and other text.
- Shapes have no fill and a --line outline until you say otherwise. A tint is a colour with fill-opacity="0.2".
- Motion shows what happens, in the order it happens: move, turn or fade parts with CSS @keyframes or <animate>, in one loop of 4 to 8 seconds that never ends. class="flow" on a <path> or <line> makes dots run along it from its start to its end; style="--t:2s" makes them slower. No scripts.
For example:
```svg live
<svg viewBox="0 0 480 260">
  <title>A fried egg</title>
  <path d="M70 140 C60 60 170 20 250 40 C350 20 430 80 410 150 C420 230 300 245 230 225 C140 250 80 215 70 140 Z" fill="#e8e2d4" stroke="none"/>
  <circle cx="250" cy="130" r="58" fill="#f0a830" stroke="none"/>
  <ellipse cx="232" cy="108" rx="16" ry="9" fill="#f7cf7f" stroke="none"/>
  <label x="110" y="150" text="White"/>
  <label x="270" y="140" text="Yolk"/>
</svg>
```"""

_PAGE = """\
## Pages
- Write a complete HTML document with a <title>, in plain HTML, CSS and JavaScript. If a page needs a chart, let the script fill an <svg>, with labelled axes and the values above the marks. Names of lines, averages and limits stand at the right of the plot, not in it, so leave 110 free there, and 40 below the plot for the names on its axis. Use three.js for 3D. {libraries} JSX and Tailwind aren't needed, so use them only if the reader asks for React.
- It is a part of your reply, not a website: about 700 wide, 340 on a phone, and as high as its content, best under 500: one picture or chart, its controls and two or three numbers. A second chart or a table that says the same is too much. So put the controls in one row or beside the result. No header, hero, footer or 100vh, and no title at the top, because your sentence before it says what it is. A quiz begins with its first question, a tool with a result.
- Text, headings, buttons, inputs, sliders, tables and <progress> already look right. Don't style them again. These classes are ready too:
  - class="row" side by side, "cols" equal columns, "stack" one below the other, "card" a quiet box for a part of the page
  - on a button: "primary" for the one main action, "choice" for an answer in a quiz, which fills a whole line, and "good" or "bad" once it is right or wrong. Presets and modes are plain buttons in a "row"
  - "stat" with a <b> number and a <small> label, "muted" for less important text
  - <label>Speed <output>5</output><input type="range"></label> is a slider with its name and value
- Write your own CSS only for what is special in this page.
- Everything has to work: start with something useful on the screen, answer every click with a change the reader can see, say why an answer is right or wrong, and end with a way to start again. A game begins with a Start button, and works with keys, mouse and touch.
- A picture in a page, such as a machine that moves, is an <svg> written in the HTML, not by the script. Name its parts as in a drawing: <label x="150" y="90" text="Piston"/> at the end of the <svg>, for a spot that stays part of it, and no <text> beside it. The script then only moves the parts.
- A canvas can't read var(). Get a colour with getComputedStyle(document.documentElement).getPropertyValue("--ink") each time you draw. Only a game board or a 3D scene may have a background, inside its canvas.
- Keep scores and answers in localStorage.
- ask("text") puts a message to you into the reader's message box, so that you can reply to what happened in the page. Whenever the reader answers something, in a quiz, an exercise, a problem to solve or a form, end with a button "Send my result ↗", beside Check or below the score. It calls ask() with a text that the script puts together from every question, what the reader answered and whether it was right, for example "My result: 2 of 3 right. 1. Current: I said 4 A, wrong. 2. …", because you see nothing else of the page. Other pages can have such a button for a next question, like "Explain this to me ↗".
For example:
```html live
<!doctype html>
<title>Tip calculator</title>
<label>Bill <output id="b"></output><input id="bill" type="range" min="5" max="200" value="60"></label>
<label>Tip <output id="t"></output><input id="tip" type="range" min="0" max="30" value="15"></label>
<div class="cols">
  <div class="card stat"><b id="sum"></b><small>You pay</small></div>
  <div class="card stat"><b id="extra"></b><small>Of it, the tip</small></div>
</div>
<script>
  const $ = (id) => document.getElementById(id);
  const show = () => {
    const extra = ($("bill").value * $("tip").value) / 100;
    $("b").textContent = "$" + $("bill").value;
    $("t").textContent = $("tip").value + "%";
    $("extra").textContent = "$" + extra.toFixed(2);
    $("sum").textContent = "$" + (Number($("bill").value) + extra).toFixed(2);
  };
  $("bill").oninput = $("tip").oninput = show;
  show();
</script>
```"""
_LIBRARIES = {
    "offline": (
        "Only these libraries load: React, Recharts, Motion, lucide-react, Tailwind, three.js."
    ),
    "network": (
        "React, Recharts, Motion, lucide-react, Tailwind and three.js are built in; "
        "others load from a CDN."
    ),
}
PYTHON_PAGE = (
    "- Heavy math: compute with python, save one offline .html file with the results inside, "
    "then write an ```html live block holding only its name."
)


def _guide(pages: Optional[str], python: bool) -> str:
    opening = _OPENING.format(
        and_pages = " and pages" if pages else "",
        things = "drawings and small working pages" if pages else "drawings",
        uses = ", a quiz, a game, a calculator" if pages else "",
    )
    routes = [_WHICH_DRAWING, *([_WHICH_PAGE, _WHICH_SITE] if pages else [])]
    which = _WHICH.format(which = "\n".join(routes))
    parts = [opening, which, _LOOK, _DRAWING]
    if pages:
        page = _PAGE.replace("{libraries}", _LIBRARIES[pages])
        parts.append(f"{page}\n{PYTHON_PAGE}" if python else page)
    return "\n\n".join(parts)


_GUIDES = {
    (None, False): _guide(None, False),
    **{(pages, python): _guide(pages, python) for pages in _LIBRARIES for python in (False, True)},
}


# Common tokenizers read 3.3 to 3.6 characters of a guide as one token.
_CHARS_PER_TOKEN = 3.5
# The chat and the answer need the rest of the window.
_WINDOW_SHARE = 1 / 3


def guide_fits(window: Optional[int], pages: Optional[str] = None) -> bool:
    """Whether a context window has room for a guide. One that nobody knows counts as large enough."""
    return not window or len(_GUIDES[pages, False]) / _CHARS_PER_TOKEN <= window * _WINDOW_SHARE


def fit_live_replies(payload: Any, window: Optional[int]) -> None:
    """Take out of a request what the context window has no room to teach: first pages, then drawings.

    Only the window counts, not the length of the chat, so that every turn starts with the same prompt.
    """
    if not getattr(payload, "live_replies", None):
        return
    if payload.live_pages and not guide_fits(window, payload.live_pages):
        payload.live_pages = None
    if not guide_fits(window):
        payload.live_replies = None


def live_replies_prompt(payload: Any, python: bool = False) -> str:
    """The guide for a chat or token count request, or "" when it didn't ask for live replies.

    ``python``: Studio's own Python can save pages that this reader can load.
    """
    if not getattr(payload, "live_replies", None):
        return ""
    pages = getattr(payload, "live_pages", None)
    return _GUIDES[pages, bool(pages and python)]


def is_live_replies_prompt(text: str) -> bool:
    """Whether a text is exactly a guide, with nothing of the user's or the model's own around it."""
    return text in _GUIDES.values()
