# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the page agent offers as a target, and that an action reaches the thing the model read about."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

AGENT = Path(__file__).resolve().parents[2] / "studio/frontend/src/features/browser/agent"


@pytest.fixture(scope = "module")
def source():
    js = f"import({json.dumps((AGENT / 'page-agent.ts').as_uri())}).then((m) => console.log(JSON.stringify(m.pageAgentSource())))"
    cmd = ["node", "--experimental-strip-types", "--no-warnings", "-e", js]
    return json.loads(subprocess.run(cmd, check = True, capture_output = True, text = True).stdout)


@pytest.fixture(scope = "module")
def browser():
    with sync_playwright() as p:
        with getattr(p, os.environ.get("PW_BROWSER", "chromium")).launch() as browser:
            yield browser


@pytest.fixture
def agent(browser, source):
    block = re.search(
        r"const AGENT_ERRORS = \[(.*?)\n\];", (AGENT / "executor.ts").read_text("utf-8"), re.S
    ).group(1)
    allowed = [re.compile(body) for body in re.findall(r"^\s*/(.*)/,$", block, re.M)]
    with browser.new_page(viewport = {"width": 1000, "height": 800}) as page:

        def start(html):
            page.set_content(html)
            page.evaluate(source)

            def run(op, **args):
                answer = page.evaluate(
                    "(c) => window[Symbol.for('unsloth.agent')].run(c)", {"op": op, **args}
                )
                # An error the panel does not know reaches the model as a generic one.
                assert answer["ok"] or any(p.search(answer["error"]) for p in allowed), answer
                return answer

            def ref(name):
                found = re.search(r"\[(r\d+)\][^\n|\[]*" + re.escape(name), run("snapshot")["text"])
                assert found, run("snapshot")["text"]
                return found.group(1)

            return page, run, ref

        yield start


ROWS = """<div id=list></div><script>const list = document.getElementById('list');
function draw(names) { if (!list.children.length) list.innerHTML = '<div><span></span> <button>Delete</button></div>'.repeat(3);
  [...list.children].forEach((row, i) => { row.firstChild.textContent = names[i]; row.lastChild.onclick = () => window.hit = names[i]; }); }
draw(['Alice 1 min ago', 'Bob 2 min ago', 'Carol 3 min ago'])</script>"""


def test_a_reused_row_is_not_taken_for_the_record_the_model_read(agent):
    page, run, _ref = agent(ROWS)
    bob = re.findall(r"\[(r\d+)\]", run("snapshot")["text"])[1]
    page.evaluate("draw(['Zed now', 'Alice 1 min ago', 'Bob 2 min ago'])")
    refused = run("click", ref = bob)
    assert not refused["ok"] and "browser_snapshot" in refused["error"]
    assert not run("describe", ref = bob)["ok"]
    assert page.evaluate("window.hit") is None
    # Read again, the ref stands for what is there now; a clock ticking beside it is no other record.
    run("snapshot")
    page.evaluate("draw(['Zed now', 'Alice 7 min ago', 'Bob 8 min ago'])")
    assert run("click", ref = bob)["ok"]
    assert page.evaluate("window.hit") == "Alice 7 min ago"


def test_a_row_is_told_from_another_by_its_id_and_by_where_the_old_one_went(agent):
    rows = "".join(
        f"<div><span>{n}</span> <button>Cancel</button></div>" for n in ("Order 1042", "Order 1043")
    )
    page, run, _ref = agent(rows)
    first = re.findall(r"\[(r\d+)\]", run("snapshot")["text"])[0]
    page.evaluate("document.querySelector('span').textContent = 'Order 2077'")
    assert "something else" in run("click", ref = first)["error"]
    page, run, _ref = agent(rows.replace("Order 1042", "Ann").replace("Order 1043", "Bob"))
    first = re.findall(r"\[(r\d+)\]", run("snapshot")["text"])[0]
    page.evaluate(
        "[...document.querySelectorAll('span')].forEach((s, i) => s.textContent = ['Ann Marie', 'Ann'][i])"
    )
    assert "something else" in run("click", ref = first)["error"]


@pytest.mark.parametrize(
    "html,name,change",
    [
        (
            "<p id=h>Storm reaches coast</p><button>Next slide</button>",
            "Next slide",
            "h.textContent = 'Markets close higher'",
        ),
        ("<b id=h>is typing</b><button>Call</button>", "Call", "h.textContent = 'online'"),
        ("<b id=h>Thinking</b><button>Stop</button>", "Stop", "h.textContent = 'Searching'"),
        (
            "<p id=h>Bob vor 59 Minuten</p><button>Antwort</button>",
            "Antwort",
            "h.textContent = 'Bob vor 1 Stunde'",
        ),
        (
            "<p>AAPL <i id=h>up</i> <button>Trade</button></p><p>MSFT up <button>Trade</button></p>",
            "Trade",
            "h.textContent = 'down'",
        ),
        (
            "<a href='#x'><b id=h></b>The quick brown fox jumps over a lazy dog and then wanders considerably further north again</a>",
            "quick",
            "h.textContent = 'New '",
        ),
        ("<button id=h>Add to cart</button>", "Add to cart", "h.textContent = 'Add to cart (2)'"),
    ],
)
def test_a_live_page_does_not_wear_out_its_refs(agent, html, name, change):
    page, run, ref = agent(f"<div>{html}</div>")
    held = ref(name)
    page.evaluate(change)
    assert run("click", ref = held)["ok"]


@pytest.mark.parametrize(
    "before,after",
    [("Delete", "Delete all"), ("Buy 5M tokens", "Buy 500M tokens"), ("Follow", "Block")],
)
def test_a_button_that_became_another_is_not_pressed(agent, before, after):
    page, run, ref = agent(f"<button id=b>{before}</button>")
    held = ref(before)
    page.evaluate("(text) => b.textContent = text", after)
    assert "something else" in run("click", ref = held)["error"]


def test_a_field_keeps_its_ref_whatever_is_typed_in_it(agent):
    page, run, ref = agent(
        "<div>To <div contenteditable role=textbox aria-label=To>Ann</div></div><div contenteditable id=e>hello</div>"
    )
    to = ref("To")
    page.evaluate(
        "document.querySelector('[contenteditable]').textContent = 'Someone else entirely'"
    )
    assert run("type", ref = to, text = "Bob")["ok"]
    # The gate reads what is written in an editor; Always allow is kept by its label, which typing never changes.
    page.evaluate("e.focus()")
    info = run("describe", ref = "")["info"]
    assert (info["name"], info["label"]) == ("hello", "")


def test_options_drawn_by_their_label_can_be_read_and_chosen(agent):
    page, run, ref = agent(
        "<style>input{display:none}label{display:block;padding:10px;width:200px}</style>"
        "<label><input type=radio name=plan value=a>Basic</label><label><input type=radio name=plan value=b>Pro</label>"
        "<label><input type=checkbox>Updates</label><label>Upload<input type=file></label>"
    )
    text = run("snapshot")["text"]
    assert 'radio "Pro" unchecked' in text and 'file-input "Upload"' in text
    assert run("select", ref = ref("Pro"), value = "true")["ok"]
    assert run("click", ref = ref("Updates"))["ok"]
    assert page.evaluate("[...document.querySelectorAll(':checked')].length") == 2
    assert 'radio "Pro" checked' in run("snapshot")["text"]
    # The gate still sees the file field behind the label.
    assert run("describe", ref = ref("Upload"))["info"]["type"] == "file"


def test_what_only_a_script_makes_clickable_gets_a_ref(agent):
    page, run, ref = agent(
        "<style>.go{cursor:pointer}</style><div class=go id=a><b>Open</b> settings</div>"
        "<div class=go><a href='/x'>A link</a> in a card</div><h3 class=go id=h>Shipping</h3>"
        "<table><tr class=go id=r><td>Order 7</td><td>paid</td></tr><tr><td class=go id=d>14</td><td>15</td></tr></table>"
        "<script>for (const id of ['a', 'h', 'r', 'd']) document.getElementById(id).addEventListener('click', () => window.hit = id)</script>"
    )
    text = run("snapshot")["text"]
    assert len(re.findall(r"clickable", text)) == 2, text
    assert re.search(r"^\[r\d+\] Order 7 \| paid$", text, re.M), text
    assert re.search(r"^\[r\d+\] 14 \| 15$", text, re.M), text
    for name, hit in (("Open settings", "a"), ("Shipping", "h"), ("Order 7", "r"), ("14", "d")):
        assert run("click", ref = ref(name))["ok"]
        assert page.evaluate("window.hit") == hit


DENSE = "<style>p{margin:0;font-size:4px;line-height:4px}</style>" + "".join(
    f"<p>Paragraph {i} {'word ' * 12}</p>" for i in range(400)
)


def test_an_open_dialog_is_read_before_a_page_too_long_to_show(agent):
    dialog = "<div role=dialog aria-modal=true style='position:fixed;inset:200px;background:#fff{}'><h2>Delete project?</h2><button>Keep it</button></div>"
    _page, run, _ref = agent(DENSE + dialog.format(""))
    text = run("snapshot")["text"]
    assert text.index("Keep it") < text.index("Behind the dialog:") < text.index("Paragraph 0")
    assert text.count("Keep it") == 1 and "more below" in text
    _page, run, _ref = agent("<p>Shop</p>" + dialog.format(";display:none"))
    assert run("snapshot")["text"] == "Shop"


def test_scrolling_a_dense_page_skips_nothing(agent):
    page, run, _ref = agent(DENSE)
    seen = set()
    for _ in range(12):
        seen |= {int(n) for n in re.findall(r"Paragraph (\d+) ", run("snapshot")["text"])}
        if "bottom" in run("scroll", direction = "down").get("note", ""):
            break
    assert sorted(seen) == list(range(400))
    # Scrolled to its end: the last screen is itself too long, so a view goes on where the one before was cut.
    assert page.evaluate("scrollY + innerHeight >= document.documentElement.scrollHeight")


WEB_COMPONENT = """<x-bar></x-bar><script>customElements.define('x-bar', class extends HTMLElement { connectedCallback() {
  const root = this.attachShadow({mode: 'open'});
  root.innerHTML = '<style>:host{position:sticky;top:0;display:block}</style><button id=b>Menu</button><input id=i aria-label=Ask>';
  root.getElementById('b').onclick = () => window.hit = 'menu';
  root.getElementById('i').onkeydown = (e) => { if (e.key === 'Enter') window.sent = e.target.value; }; } })</script>"""


def test_controls_in_a_web_component_can_be_found_clicked_and_typed_in(agent):
    page, run, ref = agent(WEB_COMPONENT)
    assert 'button "Menu"' in run("find", query = "menu")["text"]
    assert run("click", ref = ref("Menu"))["ok"]
    assert page.evaluate("window.hit") == "menu"
    run("focus", ref = ref("Ask"))
    assert run("type", ref = ref("Ask"), text = "hello")["ok"]
    assert run("describe", ref = "")["info"]["name"] == "Ask"
    run("press", key = "Enter")
    assert page.evaluate("window.sent") == "hello"
    # A real overlay is still one.
    page.evaluate(
        "document.body.insertAdjacentHTML('beforeend', '<div style=\"position:fixed;inset:0;background:#000\"></div>')"
    )
    assert "covered" in run("click", ref = ref("Menu"))["error"]


@pytest.mark.parametrize(
    "handler,follows",
    [
        ("window.hit = 1", True),
        ("event.preventDefault(); window.hit = 1", False),
        ("window.hit = 1; return false", False),
        ("event.stopPropagation(); window.hit = 1", True),
        ("event.stopPropagation(); window.hit = 1; return false", False),
    ],
)
def test_a_button_inside_a_link_runs_before_the_link_is_followed(agent, handler, follows):
    page, run, ref = agent(
        f"<a href='https://example.com/item' target=_blank>Lamp <button onclick='{handler}'>Save</button></a>"
    )
    # The link stays in what the panel checks: a browser follows it unless the button's handler says no.
    assert run("describe", ref = ref('"Save"'))["info"]["href"] == "https://example.com/item"
    went = run("click", ref = ref('"Save"'), directLinks = True).get("navigate")
    assert page.evaluate("window.hit") == 1
    assert went == ("https://example.com/item" if follows else None)
    assert page.evaluate("document.links[0].getAttribute('href')") == "https://example.com/item"
    assert run("click", ref = ref("Lamp"), directLinks = True)["navigate"] == "https://example.com/item"
    assert page.url == "about:blank"


def test_a_link_drawn_only_by_its_children_keeps_its_ref(agent):
    page, run, ref = agent(
        "<div style='position:fixed;top:0;left:0;right:0;height:30px'>Header</div><div style='margin-top:200px'>"
        "<a href='#x' style='display:contents' onclick='window.hit = 1'><div>Read more</div></a></div>"
    )
    assert run("click", ref = ref("Read more"))["ok"]
    assert page.evaluate("window.hit") == 1


def test_dropdowns_show_every_option_and_take_only_the_one_meant(agent):
    options = [f"Land {i}" for i in range(20)] + [
        "Australia",
        "United States",
        "US Minor Outlying Islands",
    ]
    page, run, ref = agent(
        "<select aria-label=Country>"
        + "".join(f"<option>{o}</option>" for o in options)
        + "<option disabled>Atlantis</option></select>"
        "<select aria-label=Colours multiple><option selected>red</option><option>blue</option></select>"
        "<select aria-label=Prefecture><option>大阪府</option><option>東京都</option></select>"
    )
    country = ref("Country")
    assert "Australia" not in run("snapshot")["text"]
    assert "US Minor Outlying Islands" in run("snapshot", ref = country)["text"]
    assert "Australia" in run("find", query = "australia")["text"]

    def chosen(name):
        return page.evaluate(
            "(n) => [...document.querySelector(`[aria-label=${n}]`).selectedOptions].map((o) => o.text)",
            name,
        )

    assert run("select", ref = country, value = "us")["ok"]
    assert chosen("Country") == ["US Minor Outlying Islands"]
    assert run("select", ref = country, value = "land 1")["ok"] and chosen("Country") == ["Land 1"]
    assert "several options" in run("select", ref = country, value = "Lan")["error"]
    assert "can't be chosen now" in run("select", ref = country, value = "atlantis")["error"]
    assert run("select", ref = ref("Colours"), value = "blue")["ok"]
    assert chosen("Colours") == ["red", "blue"]
    assert run("select", ref = ref("Prefecture"), value = "京")["ok"]
    assert chosen("Prefecture") == ["東京都"]


def test_sliders_and_number_fields_take_a_value(agent):
    page, run, ref = agent(
        "<input type=range aria-label=Volume min=0 max=50 value=5><input type=number aria-label=Count value=42><button disabled>Save</button>"
    )
    assert 'value="5" from 0 to 50' in run("snapshot")["text"]
    assert run("type", ref = ref("Volume"), text = "30")["ok"]
    assert page.evaluate("document.querySelector('[type=range]').value") == "30"
    assert not run("type", ref = ref("Volume"), text = "loud")["ok"]
    run("focus", ref = ref("Count"))
    assert run("press", key = "Backspace")["ok"]
    assert page.evaluate("document.querySelector('[type=number]').value") == "4"
    assert "disabled" in run("click", ref = ref("Save"))["error"]


def test_a_dialog_scrolls_and_closes_before_the_page_behind_it(agent):
    page, run, _ref = agent(
        "<div style='height:3000px'>Page</div><dialog><div id=box style='height:200px;overflow:auto'>"
        + "".join(f"<p>Term {i}</p>" for i in range(60))
        + "</div></dialog><script>document.querySelector('dialog').showModal()</script>"
    )
    run("scroll", direction = "down")
    assert page.evaluate("[scrollY, box.scrollTop > 0]") == [0, True]
    assert run("press", key = "Escape")["ok"]
    assert page.evaluate("document.querySelector('dialog').open") is False


def test_a_panel_scrolls_by_a_ref_inside_it_and_says_how_much_there_is(agent):
    page, run, ref = agent(
        "<body style='margin:0'><div style='display:flex;height:800px'><div id=side style='width:200px;overflow:auto'>"
        + "".join(f"<button style='display:block'>Chat {i}</button>" for i in range(90))
        + "</div><div style='flex:1;overflow:auto'><div style='height:4000px'>Messages</div></div></div>"
    )
    assert "of 4000px of the panel" in run("snapshot")["text"]
    chat = ref('"Chat 1"')
    assert run("scroll", ref = chat, direction = "down", within = True)["ok"]
    assert page.evaluate("side.scrollTop") > 300
    # Off screen now: the ref comes into view first, as without a direction.
    assert run("scroll", ref = chat, direction = "down", within = True)["ok"]
    assert page.evaluate("side.scrollTop") < 100


def test_a_framed_pages_confirm_is_no_and_the_model_hears_it(agent):
    page, run, ref = agent(
        "<button onclick=\"if (confirm('Delete 3 files?')) window.gone = 1; alert('Checked'); window.ran = (window.ran || 0) + 1\">Delete</button>"
        "<form onsubmit=\"if (!confirm('Send it?')) return false\"><input aria-label=Name></form>"
    )
    note = run("click", ref = ref('"Delete"'), framed = True)["note"]
    assert "Delete 3 files?" in note and "took that as no" in note and "Checked" in note
    assert page.evaluate("[window.gone, window.ran]") == [None, 1]
    sent = run("press", key = "Enter", ref = ref("Name"), framed = True)["note"]
    assert "Send it?" in sent and "Submitted" not in sent
    # A native view shows the user the page's own dialog.
    shown = []
    page.on("dialog", lambda dialog: (shown.append(dialog.message), dialog.accept()))
    run("click", ref = ref('"Delete"'))
    assert shown == ["Delete 3 files?", "Checked"] and page.evaluate("window.gone") == 1


def test_a_card_keeps_the_words_its_label_leaves_out(agent):
    _page, run, _ref = agent(
        "<style>.go{cursor:pointer}</style><div class=go aria-label='Product card'><p>Lamp $49</p><p>Only 2 left</p></div>"
        f"<div class=go>{'<p>A long article paragraph. </p>' * 12}</div>"
    )
    text = run("snapshot")["text"]
    assert 'clickable "Product card"' in text and "Lamp $49" in text and "Only 2 left" in text
    assert text.count("clickable") == 1
    words = (
        "A lamp with a very long description that goes on past what a name can hold and then costs "
    )
    _page, run, _ref = agent(
        f"<style>.go{{cursor:pointer}}</style><div class=go>{words}$49</div><h3 class=go>{words}$59</h3>"
    )
    text = run("snapshot")["text"]
    assert "$49" in text and "$59" in text and len(re.findall(r"\[r\d+\]", text)) == 2


def test_a_clickable_picture_keeps_its_words(agent):
    page, run, ref = agent(
        "<img alt='Next photo' width=40 height=40 style='cursor:pointer' onclick='window.hit = 1'>"
    )
    text = run("snapshot")["text"]
    assert re.search(r'^\[r\d+\] image "Next photo"$', text, re.M), text
    assert run("click", ref = ref("Next photo"))["ok"] and page.evaluate("window.hit") == 1


def test_a_block_too_long_for_the_last_screen_ends_the_scrolling(agent):
    lines = "\n".join(f"L{i} {'log words ' * 25}" for i in range(260))
    _page, run, _ref = agent(
        f"<body style='margin:0'><pre style='font-size:5px;line-height:5px;margin:0'>{lines}</pre>"
    )
    for _ in range(12):
        run("snapshot")
        if "bottom" in run("scroll", direction = "down").get("note", ""):
            break
    else:
        raise AssertionError("scrolling never reached the bottom")


def test_escape_leaves_a_panel_that_is_no_modal_dialog(agent):
    page, run, _ref = agent("<dialog open id=d><p>Editor panel</p></dialog>")
    run("press", key = "Escape")
    assert page.evaluate("d.open") is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "--confcutdir", str(Path(__file__).parent)]))
