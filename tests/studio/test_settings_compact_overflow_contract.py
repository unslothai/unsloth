"""Responsive overflow contracts for the settings dialog."""

import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SETTINGS_DIALOG = REPO / "studio/frontend/src/features/settings/settings-dialog.tsx"
API_MONITOR_PAGE = REPO / "studio/frontend/src/features/api-monitor/api-monitor-page.tsx"
MONITOR_LINK = REPO / "studio/frontend/src/features/settings/components/monitor-link.tsx"
REMOTE_ACCESS = REPO / "studio/frontend/src/features/settings/components/remote-access-section.tsx"
URL_PILL = REPO / "studio/frontend/src/features/settings/components/url-pill.tsx"
GENERAL_TAB = REPO / "studio/frontend/src/features/settings/tabs/general-tab.tsx"
SETTINGS = REPO / "studio/frontend/src/features/settings"


def test_dialog_content_can_shrink_inside_the_dialog_grid():
    source = SETTINGS_DIALOG.read_text(encoding = "utf-8")
    assert "flex h-full min-h-0 min-w-0 w-full" in source
    # Stacks on dialog width, not viewport breakpoints: UI scale does not change the viewport.
    at = source.index("min-w-0 w-full data-stacked:flex-col")
    tag = source[source.rindex("<div", 0, at) : source.index(">", at)]
    assert (
        "data-stacked={stacked || undefined}" in tag
    ), "the stacking attribute left the flex container"
    assert "group/settings" in tag, "the stacked children read group/settings off this container"
    assert "relative flex min-h-0 min-w-0 flex-1 flex-col" in source


def test_api_monitor_entries_and_expanded_text_can_shrink():
    source = API_MONITOR_PAGE.read_text(encoding = "utf-8")
    # Flex parents need min-w-0 or long model ids widen layout; rows are cards since #14455.
    entry_cards = [
        set(literal.split())
        for literal in re.findall(r'"([^"\n]*)"', source)
        if {"flex", "flex-col", "w-full"} <= set(literal.split())
        and any(token.startswith("gap-") for token in literal.split())
        and not any(token.startswith("max-w-") for token in literal.split())
    ]
    # The collapsed and the expanded entry card; the page <main> is width-capped, not a card.
    assert len(entry_cards) >= 2, "the API monitor entry card containers moved; re-derive this"
    for tokens in entry_cards:
        assert "min-w-0" in tokens, sorted(tokens)
    assert '<section className="flex min-w-0 flex-col gap-1.5">' in source
    # Prompt and reply are unbounded user text: height-capped, scrollable, wrapped; read as tokens.
    # The rounding is now conditional (pill for one line), so whitespace-pre-wrap marks the box.
    text_boxes = [
        set(literal.split())
        for literal in re.findall(r'"([^"\n]*)"', source)
        if "whitespace-pre-wrap" in set(literal.split())
    ]
    assert text_boxes, "no wrapped, rounded text box in the API monitor"
    for tokens in text_boxes:
        assert {"max-h-72", "overflow-auto", "break-words"} <= tokens, sorted(tokens)
    assert 'className="min-w-0 break-all font-mono' in source


def test_settings_monitor_link_can_shrink():
    source = MONITOR_LINK.read_text(encoding = "utf-8")
    assert "flex w-full min-w-0 items-center gap-3" in source
    assert '<span className="truncate text-sm font-semibold text-foreground">' in source
    assert '<span className="min-h-[1lh] truncate text-xs text-muted-foreground">' in source
    assert re.search(
        r'<SettingsSection\s+title=\{t\("settings\.resources\.liveMonitor\.apiTitle"\)\}', source
    ), "MonitorLink no longer renders its own titled SettingsSection"
    # Where a page hides that heading (the API tab, #15467), the link must sit inside a titled section there.
    for tsx in SETTINGS.rglob("*.tsx"):
        page = tsx.read_text(encoding = "utf-8")
        for use in re.finditer(r"<MonitorLink\b[^>]*\bhideHeading\b", page):
            before = page[: use.start()]
            opened = before.rfind("<SettingsSection")
            assert (
                opened != -1 and "</SettingsSection>" not in before[opened:]
            ), f"{tsx.name}: MonitorLink hides its heading outside a titled SettingsSection"


def _divs_around(source, marker):
    """className of every <div> still open where `marker` appears, outermost first."""
    stack = []
    for tag in re.finditer(r"<div\b[^>]*>|</div>", source[: source.index(marker)]):
        text = tag.group(0)
        if text == "</div>":
            stack.pop()
        elif not text.endswith("/>"):
            classes = re.search(r'className="([^"]*)"', text)
            stack.append(classes.group(1) if classes else "")
    return stack


def test_remote_access_card_can_shrink():
    source = REMOTE_ACCESS.read_text(encoding = "utf-8")
    assert re.search(r"<RemoteUrlPanel\b[^>]*\bstatus=\{status\}", source)
    panel = source[source.index("function RemoteUrlPanel") :]
    panel = panel[: panel.index("\n}\n")]
    pill_use = re.search(r"<UrlPill\b[^>]*\burl=\{status\.url\}", panel)
    assert pill_use, "the remote URL is no longer shown through UrlPill"
    # A long URL wraps only if every flex row around the pill may shrink below its content (min-w-0);
    # a column stretches its children to its own width (#21951 stacks the card as one column).
    for classes in _divs_around(panel, pill_use.group()):
        words = classes.split()
        if "flex" in words and "flex-col" not in words:
            assert "min-w-0" in words, f"the URL sits in a flex row that cannot shrink: {classes!r}"
    pill = URL_PILL.read_text(encoding = "utf-8")
    assert "block w-full break-all border" in pill
    assert '"relative min-w-0"' in pill


def test_embedding_model_controls_stack_on_the_narrowest_viewports():
    # Follow the component, not a filename: the picker has moved tabs before.
    owners = [
        path
        for path in sorted(SETTINGS.rglob("*.tsx"))
        if "<EmbeddingModelPicker" in path.read_text(encoding = "utf-8")
    ]
    assert owners, "no settings surface renders EmbeddingModelPicker"

    missing = [
        str(path.relative_to(REPO))
        for path in owners
        if not (
            # Quoted class string: whole className, or a cn(...) argument as #12875 writes it.
            '"max-[360px]:flex-col max-[360px]:items-stretch max-[360px]:gap-3"'
            in (source := path.read_text(encoding = "utf-8"))
            and ("max-[360px]:w-full" in source or "max-[360px]:flex-1" in source)
        )
    ]
    assert missing == []
