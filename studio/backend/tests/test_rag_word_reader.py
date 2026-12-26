# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import zipfile

import pytest

pytest.importorskip("docx")

from fastapi import UploadFile  # noqa: E402

from core.rag import parsers  # noqa: E402
from routes import rag as rag_routes  # noqa: E402

_MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
_MACRO = "application/vnd.ms-word.document.macroEnabled.main+xml"
_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006"
_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    f'xmlns:m="{_OFFICE}/math" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
    'xmlns:w15="http://schemas.microsoft.com/office/word/2012/wordml"'
)


def _links(*links) -> str:
    return (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" Type="{_OFFICE}/relationships/{kind}" Target="{target}"/>'
            for i, (kind, target) in enumerate(links, 1)
        )
        + "</Relationships>"
    )


def _word(
    tmp_path,
    body,
    *,
    name = "file.docx",
    main = "document",
    main_type = _MAIN,
    links = (),
    members = None,
    rewrite = lambda text: text,
    **parts,
):
    files = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/word/{main}.xml" ContentType="{main_type}"/></Types>'
        ),
        "_rels/.rels": _links(("officeDocument", f"word/{main}.xml")),
        f"word/{main}.xml": f"<w:document {_NS}><w:body>{body}</w:body></w:document>",
        f"word/_rels/{main}.xml.rels": _links(*((p, f"{p}.xml") for p in parts), *links),
        **{f"word/{p}.xml": f"<w:{p} {_NS}>{xml}</w:{p}>" for p, xml in parts.items()},
    }
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for member, text in files.items():
            archive.writestr(member, rewrite(text))
        for member, data in (members or {}).items():
            archive.writestr(member, data)
    return path


def _r(text):
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def _p(text, props = ""):
    return f"<w:p><w:pPr>{props}</w:pPr>{_r(text)}</w:p>"


def _text(path) -> str:
    return "\n".join(page.text for page in parsers.parse(str(path)))


def _comments(path) -> str:
    return "\n".join(page.text for page in parsers.word_comments(str(path)))


def _chat(path) -> str:
    return "\n".join(page.text for page in parsers.parse_for_chat(str(path)))


def _commented(text, comment_id = 1):
    return f'<w:commentRangeStart w:id="{comment_id}"/>{_r(text)}<w:commentRangeEnd w:id="{comment_id}"/>'


def _comment(
    text,
    comment_id = 1,
    author = "Sam",
):
    return f'<w:comment w:id="{comment_id}" w:author="{author}"><w:p>{_r(text)}</w:p></w:comment>'


@pytest.mark.parametrize("kind", ["page", "column"])
def test_a_page_or_column_break_keeps_the_words_apart(tmp_path, kind):
    body = f'<w:p>{_r("Total")}<w:r><w:br w:type="{kind}"/></w:r>{_r("Appendix")}</w:p>'
    assert _text(_word(tmp_path, body)) == "Total\nAppendix"


def test_an_emoji_kept_only_in_the_compatibility_copy_is_read_once(tmp_path):
    body = (
        '<w:p><w:r><w:t>Done </w:t><mc:AlternateContent><mc:Choice Requires="w16se"/>'
        "<mc:Fallback><w:t>\u2764</w:t></mc:Fallback></mc:AlternateContent></w:r></w:p>"
    )
    assert _text(_word(tmp_path, body)) == "Done \u2764"


@pytest.mark.parametrize("quote", ['"', "'"])
def test_a_strict_word_file_is_read(tmp_path, quote):
    def strict(text):
        for name in ("wordprocessingml", "officeDocument"):
            text = text.replace(
                f"http://schemas.openxmlformats.org/{name}/2006/",
                f"http://purl.oclc.org/ooxml/{name}/",
            )
        return text.replace('"', quote)

    path = _word(
        tmp_path,
        f'<w:p>{_commented("Area is ")}<m:oMath><m:sSup><m:e><m:r><m:t>r</m:t></m:r></m:e>'
        "<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:oMath>"
        '<w:r><w:footnoteReference w:id="1"/></w:r></w:p>',
        rewrite = strict,
        footnotes = f'<w:footnote w:id="1"><w:p>{_r("Approximate.")}</w:p></w:footnote>',
        comments = _comment("Check this"),
    )
    assert _text(path) == "Area is r^{2}[1]\nFootnotes\n[1] Approximate."
    assert _comments(path) == 'Comments\n[Comment by Sam on "Area is": Check this]'


@pytest.mark.parametrize(
    "links, members",
    [
        ((("image", "NULL"),), {}),
        ((("hyperlink", "#_top"),), {}),
        ((("image", "media/image1.xyz"),), {"word/media/image1.xyz": b"\x00"}),
    ],
    ids = ["missing part", "in-page link", "no content type"],
)
def test_a_link_the_reader_does_not_need_does_not_refuse_the_file(tmp_path, links, members):
    path = _word(tmp_path, _p("Hello"), links = links, members = members)
    assert _text(path) == "Hello"


def test_a_damaged_part_the_reader_does_not_need_does_not_refuse_the_file(tmp_path):
    path = _word(
        tmp_path,
        _p("Hello"),
        links = (("theme", "theme.xml"),),
        members = {"word/theme.xml": b"<theme>damaged</theme>"},
    )
    path.write_bytes(path.read_bytes().replace(b"<theme>damaged", b"<theme>DAMAGED"))
    assert _text(path) == "Hello"


def test_damaged_comments_do_not_cost_the_document_its_text(tmp_path):
    path = _word(tmp_path, f"<w:p>{_commented('Hello')}</w:p>", comments = _comment("Check"))
    path.write_bytes(path.read_bytes().replace(b"Check", b"Chock"))
    assert _chat(path) == _text(path) == "Hello"


def test_a_followed_part_needs_no_content_type_of_its_own(tmp_path):
    path = _word(
        tmp_path,
        f'<w:p>{_r("Hello")}<w:r><w:footnoteReference w:id="1"/></w:r></w:p>',
        links = (("footnotes", "notes.part"),),
        members = {
            "word/notes.part": f'<w:footnotes {_NS}><w:footnote w:id="1">{_p("Note")}</w:footnote></w:footnotes>'
        },
    )
    assert _text(path) == "Hello[1]\nFootnotes\n[1] Note"


def test_text_that_quotes_a_strict_namespace_is_left_as_written(tmp_path):
    text = 'xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main"'
    assert _text(_word(tmp_path, _p(text))) == text


def test_a_damaged_document_is_still_refused(tmp_path):
    path = _word(tmp_path, _p("Hello"))
    path.write_bytes(path.read_bytes().replace(b"Hello", b"Jello"))
    with pytest.raises(zipfile.BadZipFile, match = "word/document.xml"):
        parsers.parse(str(path))


@pytest.mark.parametrize(
    "name, main, main_type",
    [("a.docx", "document", _MAIN), ("a.docx", "document2", _MAIN), ("a.docm", "document", _MACRO)],
)
def test_comments_name_their_author_and_the_words_they_are_on(tmp_path, name, main, main_type):
    path = _word(
        tmp_path,
        f'<w:p>{_r("Revenue rose ")}{_commented("12%")}'
        f'<w:commentRangeStart w:id="2"/><w:del w:id="9"><w:r><w:delText>old</w:delText></w:r></w:del>'
        f'{_r(" this")}</w:p><w:p>{_r("year")}<w:commentRangeEnd w:id="2"/></w:p>',
        name = name,
        main = main,
        main_type = main_type,
        comments = _comment("Check this")
        + _comment("Which one?", 2, author = "")
        + _comment("No range", 3)
        + _comment("", 4),
    )
    assert _comments(path) == (
        'Comments\n[Comment by Sam on "12%": Check this]\n[Comment on "this year": Which one?]\n'
        "[Comment by Sam: No range]"
    )
    # An index holds only the document's own text.
    assert _text(path) == "Revenue rose 12% this\nyear"


def test_a_comment_on_a_long_passage_quotes_its_start(tmp_path):
    path = _word(tmp_path, f"<w:p>{_commented('a' * 500)}</w:p>", comments = _comment("Shorten"))
    assert _comments(path) == f'Comments\n[Comment by Sam on "{"a" * 200}…": Shorten]'


def test_only_a_reader_that_asks_gets_the_comments(rag_home, tmp_path):
    data = _word(
        tmp_path, f"<w:p>{_commented('12%')}</w:p>", comments = _comment("Check")
    ).read_bytes()

    def extract(**options):
        upload = UploadFile(file = io.BytesIO(data), filename = "report.docx")
        return rag_routes.extract_text(upload, subject = "owner", **options)

    result = extract(comments = True)
    assert result["text"] == '12%\n\nComments\n[Comment by Sam on "12%": Check]'
    assert result["truncated"] is False
    assert extract()["text"] == "12%"


@pytest.mark.parametrize(
    "building_block, chat",
    [
        ("9A1B7C", "Dear [Your Name],"),
        ("DefaultPlaceholder_-1854013440", "Dear ,"),
        (None, "Dear [Your Name],"),
    ],
)
def test_chat_reads_the_prompts_a_template_author_wrote(tmp_path, building_block, chat):
    placeholder = (
        f'<w:placeholder><w:docPart w:val="{building_block}"/></w:placeholder>'
        if building_block
        else ""
    )
    field = (
        f"<w:sdt><w:sdtPr>{placeholder}<w:showingPlcHdr/></w:sdtPr>"
        f'<w:sdtContent>{_r("[Your Name]")}</w:sdtContent></w:sdt>'
    )
    path = _word(tmp_path, f'<w:p>{_r("Dear ")}{field}{_r(",")}</w:p>')
    assert _chat(path) == chat
    assert _text(path) == "Dear ,"


@pytest.mark.parametrize("checked, mark", [("1", "\u2612"), ("0", "\u2610")])
@pytest.mark.parametrize("prompt", ["", "<w:showingPlcHdr/>"])
def test_a_checkbox_control_reads_as_its_state_whatever_its_glyph(tmp_path, checked, mark, prompt):
    # A private-use character of a symbol font, as Word stores a custom check mark.
    box = (
        f'<w:sdt><w:sdtPr>{prompt}<w14:checkbox><w14:checked w14:val="{checked}"/></w14:checkbox></w:sdtPr>'
        '<w:sdtContent><w:r><w:rPr><w:rFonts w:ascii="Wingdings" w:hAnsi="Wingdings"/></w:rPr>'
        "<w:t>\uf0fe</w:t></w:r></w:sdtContent></w:sdt>"
    )
    path = _word(tmp_path, f'<w:p>{_r("Smoker ")}{box}{_r(" yes")}</w:p>')
    assert _text(path) == _chat(path) == f"Smoker {mark} yes"


@pytest.mark.parametrize(
    "runs, expected",
    [
        (_r("\uf0fe") + _r(" yes"), "\u2612 yes"),
        (_r("\u2612 yes"), "\u2612 yes"),
        (_r("No"), "No"),
        (_r("X"), "\u2612"),  # the control's own check mark
        (_r("Y"), "Y"),
    ],
)
def test_a_label_inside_a_checkbox_control_is_kept(tmp_path, runs, expected):
    props = (
        '<w14:checkbox><w14:checked w14:val="1"/><w14:checkedState w14:val="0058"/>'
        '<w14:uncheckedState w14:val="2610"/></w14:checkbox>'
    )
    box = f"<w:sdt><w:sdtPr>{props}</w:sdtPr><w:sdtContent>{runs}</w:sdtContent></w:sdt>"
    assert _text(_word(tmp_path, f"<w:p>{box}</w:p>")) == expected


_MERGED = "<w:vMerge/>"


def _cell(text, props = ""):
    return f"<w:tc><w:tcPr>{props}</w:tcPr>{_p(text)}</w:tc>"


def _row(*cells, props = ""):
    return f"<w:tr><w:trPr>{props}</w:trPr>{''.join(cells)}</w:tr>"


def _table(tmp_path, *rows):
    return _text(_word(tmp_path, f"<w:tbl>{''.join(rows)}</w:tbl>")).split("\n")


@pytest.mark.parametrize(
    "rows, expected",
    [
        (  # starts inside the wide cell above
            [
                _row(_cell("a", '<w:gridSpan w:val="2"/>'), _cell("b")),
                _row(_cell("c"), _cell("d", _MERGED), _cell("e")),
            ],
            ["a |  | b", "c | d | e"],
        ),
        ([_row(_cell("a", _MERGED), _cell("b"))], ["a | b"]),
        ([_row(_cell("a")), _row(_cell("b"), _cell("c", _MERGED))], ["a", "b | c"]),  # past its end
    ],
)
def test_a_merged_cell_with_nothing_above_it_is_an_ordinary_cell(tmp_path, rows, expected):
    assert _table(tmp_path, *rows) == expected


def test_text_hidden_under_a_merged_cell_is_not_read(tmp_path):
    top = _cell("Region A", '<w:vMerge w:val="restart"/>')
    hidden = _cell("Region A", _MERGED)
    rows = [_row(top, _cell("1")), _row(hidden, _cell("2")), _row(hidden, _cell("3"))]
    rows += [_row(_cell("Region B"), _cell("4")), _row(_cell("kept", _MERGED), _cell("5"))]
    assert _table(tmp_path, *rows) == ["Region A | 1", " | 2", " | 3", "Region B | 4", "kept | 5"]


def test_a_cell_merged_down_a_long_table_is_read_once(tmp_path):
    first = _row(_cell("Region", '<w:vMerge w:val="restart"/>'), _cell("0"))
    rest = [_row(_cell("", _MERGED), _cell(str(n))) for n in range(1, 1200)]
    assert _table(tmp_path, first, *rest) == ["Region | 0", *(f" | {n}" for n in range(1, 1200))]


@pytest.mark.parametrize("value", ["", "x", "-1"])
def test_an_unreadable_column_count_is_ignored(tmp_path, value):
    span, before, after = (
        f'<w:{tag} w:val="{value}"/>' for tag in ("gridSpan", "gridBefore", "gridAfter")
    )
    assert _table(tmp_path, _row(_cell("a", span), _cell("b"), props = before + after)) == ["a | b"]


_DECIMAL = ("decimal", "%1.")
_NUM = '<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>'
_RESTARTED = (
    '<w:num w:numId="2"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="{}">'
    '<w:startOverride w:val="1"/></w:lvlOverride></w:num>'
)


def _abstract(*levels, attributes = ""):
    return (
        f'<w:abstractNum w:abstractNumId="1"{attributes}>'
        + "".join(
            f'<w:lvl w:ilvl="{i}"><w:start w:val="1"/><w:numFmt w:val="{level[0]}"/>'
            f'{"".join(level[2:])}<w:lvlText w:val="{level[1]}"/></w:lvl>'
            for i, level in enumerate(levels)
        )
        + "</w:abstractNum>"
    )


def _item(
    text,
    level = 0,
    num = 1,
    extra = "",
):
    return _p(text, f'<w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="{num}"/></w:numPr>{extra}')


def _list(tmp_path, numbering, *items, **parts):
    return _text(_word(tmp_path, "".join(items), numbering = numbering, **parts)).split("\n")


def test_a_restarted_list_shares_its_counter_with_the_original(tmp_path):
    items = (_item("a"), _item("b"), _item("c", num = 2), _item("d"))
    numbering = _abstract(_DECIMAL) + _NUM + _RESTARTED.format(0)
    assert _list(tmp_path, numbering, *items) == ["1. a", "2. b", "1. c", "2. d"]


def test_an_unreadable_override_level_is_ignored(tmp_path):
    numbering = _abstract(_DECIMAL) + _NUM + _RESTARTED.format("0.5")
    assert _list(tmp_path, numbering, _item("a"), _item("b", num = 2)) == ["1. a", "2. b"]


def test_a_bullet_parent_restarts_its_numbered_children(tmp_path):
    numbering = _abstract(("bullet", "\u2022"), ("decimal", "%2)")) + _NUM
    items = (_item("x"), _item("x1", 1), _item("x2", 1), _item("y"), _item("y1", 1))
    lines = _list(tmp_path, numbering, *items)
    assert [lines[1], lines[2], lines[4]] == ["1) x1", "2) x2", "1) y1"]


def test_a_tracked_deleted_item_does_not_count(tmp_path):
    deleted = _item("", extra = '<w:rPr><w:del w:id="1" w:author="x"/></w:rPr>').replace(
        _r(""), '<w:del w:id="2" w:author="x"><w:r><w:delText>gone</w:delText></w:r></w:del>'
    )
    lines = _list(tmp_path, _abstract(_DECIMAL) + _NUM, _item("a"), deleted, _item("b"))
    assert [line for line in lines if line] == ["1. a", "2. b"]


def test_an_item_with_a_deleted_paragraph_mark_runs_on_into_the_next(tmp_path):
    mark = '<w:rPr><w:del w:id="1" w:author="x"/></w:rPr>'
    items = (_item("a"), _item("kept, ", extra = mark), _item("also, ", extra = mark), _item("b"))
    lines = _list(tmp_path, _abstract(_DECIMAL) + _NUM, *items, _item("c"))
    assert lines == ["1. a", "2. kept, also, b", "3. c"]
    table = f"<w:tbl>{_row(_cell('x'))}</w:tbl>"
    assert (
        _text(_word(tmp_path, _p("before", mark) + table + _p("last", mark))) == "before\nx\nlast"
    )


@pytest.mark.parametrize("restart, last", [("1", "1. c"), ("0", "3. c")])
def test_a_section_break_restarts_only_the_lists_that_opt_in(tmp_path, restart, last):
    numbering = (
        _abstract(_DECIMAL, attributes = f' w15:restartNumberingAfterBreak="{restart}"') + _NUM
    )
    items = (_item("a"), _item("b", extra = "<w:sectPr/>"), _item("c"))
    assert _list(tmp_path, numbering, *items) == ["1. a", "2. b", last]


def test_a_level_that_never_restarts_keeps_counting(tmp_path):
    numbering = _abstract(_DECIMAL, ("decimal", "(%2)", '<w:lvlRestart w:val="0"/>')) + _NUM
    items = (_item("a"), _item("a1", 1), _item("b"), _item("b1", 1))
    assert _list(tmp_path, numbering, *items) == ["1. a", "(1) a1", "2. b", "(2) b1"]


def test_a_legal_list_reads_every_level_as_a_decimal(tmp_path):
    numbering = (
        _abstract(
            ("upperRoman", "Article %1"),
            ("decimalZero", "Section %1.%2", "<w:isLgl/>"),
            ("none", "%3"),
        )
        + _NUM
    )
    items = (_item("Term"), _item("Renewal", 1), _item("Notice", 2))
    assert _list(tmp_path, numbering, *items) == [
        "Article I Term",
        "Section 1.01 Renewal",
        "Notice",
    ]


@pytest.mark.parametrize(
    "level, count, last",
    [
        (("ordinal", "%1"), 12, ["11th i11", "12th i12"]),
        (("lowerLetter", "%1)"), 28, ["aa) i27", "bb) i28"]),
        (("decimal", "%1." + "x" * 300), 2, ["i1", "i2"]),
    ],
)
def test_list_labels_past_the_common_range(tmp_path, level, count, last):
    items = [_item(f"i{n}") for n in range(1, count + 1)]
    assert _list(tmp_path, _abstract(level) + _NUM, *items)[-2:] == last


def test_heading_styles_linked_to_list_levels_number_by_their_level(tmp_path):
    def style(
        style_id,
        props,
        kind = "paragraph",
    ):
        return f'<w:style w:type="{kind}" w:styleId="{style_id}">{props}</w:style>'

    in_list = '<w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr>'
    numbering = (
        _abstract(
            (*_DECIMAL, '<w:pStyle w:val="Heading1"/>'),
            ("decimal", "%1.%2", '<w:pStyle w:val="Heading2"/>'),
        )
        # A numbering style, here through basedOn, points at the list that holds the levels.
        + '<w:abstractNum w:abstractNumId="2"><w:numStyleLink w:val="ClauseList"/></w:abstractNum>'
        + _NUM
        + '<w:num w:numId="2"><w:abstractNumId w:val="2"/></w:num>'
    )
    styles = (
        style("Heading1", in_list)
        + style("Heading2", in_list)
        + style("CustomHeading2", '<w:basedOn w:val="Heading2"/>')
        + style("BaseList", in_list, "numbering")
        + style("ClauseList", '<w:basedOn w:val="BaseList"/>', "numbering")
    )
    headings = (
        ("Scope", "Heading1"),
        ("Terms", "Heading2"),
        ("Notice", "Heading2"),
        ("Fees", "Heading1"),
        ("Detail", "CustomHeading2"),
    )
    items = [_p(text, f'<w:pStyle w:val="{name}"/>') for text, name in headings]
    assert _list(tmp_path, numbering, *items, _item("Styled", num = 2), styles = styles) == [
        "1. Scope",
        "1.1 Terms",
        "1.2 Notice",
        "2. Fees",
        "2.1 Detail",
        "3. Styled",
    ]
