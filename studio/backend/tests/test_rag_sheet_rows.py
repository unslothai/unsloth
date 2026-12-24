# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.rag import chunking, store, tool
from core.rag.parsers import Page

ORDERS = "Sheet: Orders 2026\nCustomer | Orders | Returns | Refunds\n" + "\n".join(
    f"shop{i} | {i * 3} | {i} | {i % 7}" for i in range(200)
)


@pytest.fixture
def passage_with(rag_conn, monkeypatch):
    from core.rag import embeddings

    monkeypatch.setattr(embeddings, "encode", lambda texts, **_: [[1.0] for _ in texts])
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: 1)

    def ask(
        row,
        query,
        filename,
        text,
        find = tool.search_knowledge_base_with_sources,
        **options,
    ):
        scope = store.kb_scope("k")
        chunks = chunking.chunk_pages(
            [Page(text = text)], max_tokens = 200, overlap = 20, count = lambda t: len(t) // 4
        )
        store.create_document(rag_conn, scope = scope, filename = filename, sha256 = "h", document_id = "d")
        store.add_chunks(rag_conn, scope, "d", chunks, [[1.0] for _ in chunks])
        store.set_document_status(rag_conn, "d", "completed", num_chunks = len(chunks))
        rendered, sources = find(query = query, scope_kb_id = "k", top_k = 5, mode = "lexical", **options)
        assert all(source["text"] in rendered for source in sources)
        return next(source["text"] for source in sources if row in source["text"])

    return ask


@pytest.mark.parametrize(
    "find, options",
    [
        (tool.search_knowledge_base_with_sources, {}),
        (tool.search_for_autoinject, {"min_dense_score": None}),
    ],
)
def test_a_row_far_down_a_sheet_comes_with_its_column_names(passage_with, find, options):
    question = "How many orders has shop150?"
    lines = passage_with("shop151", question, "orders.xlsx", ORDERS, find, **options).split("\n")
    assert lines[:3] == ["Sheet: Orders 2026", "Customer | Orders | Returns | Refunds", "..."]
    assert "Customer: shop150; Orders: 450; Returns: 150; Refunds: 3" in lines
    assert "shop151 | 453 | 151 | 4" in lines


def test_the_first_passage_does_not_repeat_its_heading(passage_with):
    passage = passage_with("shop4", "How many orders has shop3?", "orders.xlsx", ORDERS)
    assert passage.startswith("Sheet: Orders 2026\nCustomer | Orders | Returns | Refunds\nshop0 | ")
    assert "Customer: shop3; Orders: 9; Returns: 3; Refunds: 3" in passage


@pytest.mark.parametrize(
    "filename, mark", [("cars.csv", ","), ("cars.csv", ";"), ("cars.tsv", "\t"), ("cars.psv", "|")]
)
def test_rows_of_a_text_table_come_with_their_column_names(passage_with, filename, mark):
    rows = [["mpg", "horsepower", "weight", "name"]]
    rows += [[f"{i}.5", str(i + 60), str(i + 2000), f"model{i} gl"] for i in range(200)]
    text = "\n".join(mark.join(row) for row in rows)
    passage = passage_with("model150", "How much horsepower has the model150 gl?", filename, text)
    assert passage.startswith(f"{mark.join(rows[0])}\n...\n")
    assert "mpg: 150.5; horsepower: 210; weight: 2150; name: model150 gl" in passage


def test_decimal_commas_do_not_hide_the_semicolons(passage_with):
    rows = [f"Haus {i}, Nord;{i},5;{i},25;{i},75" for i in range(200)]
    text = "\n".join(["Haus;Miete;Strom;Wasser", *rows])
    passage = passage_with("Haus 150", "Wie hoch ist die Miete von Haus 150?", "mieten.csv", text)
    assert "Haus: Haus 150, Nord; Miete: 150,5; Strom: 150,25; Wasser: 150,75" in passage


def test_a_heading_of_two_lines_under_a_title_names_every_column(passage_with):
    heading = (
        "Sheet: Houses\nDamage report\nTown |  | Displaced |  | Houses\n"
        " |  | Families | Persons | Total | Partly\n"
    )
    rows = "\n".join(f"{i}. | town{i} | {i} | {i * 5} | {i * 9} | {i * 7}" for i in range(200))
    question = "How many persons were displaced in town150?"
    passage = passage_with("town150", question, "houses.xlsx", heading + rows)
    assert passage.startswith(f"{heading}...\n")
    assert (
        "Town: 150.; town150; Displaced Families: 150; Displaced Persons: 750; "
        "Houses Total: 1350; Houses Partly: 1050"
    ) in passage


def test_a_row_of_words_is_not_taken_for_a_heading(passage_with):
    heading = "Sheet: Timetable\n | Monday | Tuesday | Friday\n"
    rows = "\n".join(f"Hour {i} | Math {i} | Art {i} | Music {i}" for i in range(200))
    passage = passage_with(
        "Hour 150", "What is on Tuesday in hour 150?", "week.xlsx", heading + rows
    )
    assert passage.startswith(f"{heading}...\n")
    assert "Hour 150; Monday: Math 150; Tuesday: Art 150; Friday: Music 150" in passage


def test_lines_about_the_report_are_not_column_names(passage_with):
    heading = (
        "Sheet: Stock\n |  |  | Stock report\nDate | 2026-12-01\nMade by | Ada\n"
        "Item | Shelf | Count | Price\n"
    )
    rows = "\n".join(f"item{i} | S{i} | {i} | {i}.5" for i in range(200))
    passage = passage_with("item150", "How many item150 are left?", "stock.xlsx", heading + rows)
    assert passage.startswith(f"{heading}...\n")
    assert "Item: item150; Shelf: S150; Count: 150; Price: 150.5" in passage


def test_years_above_the_numbers_are_column_names(passage_with):
    heading = "Sheet: Prices\nPrices in dollars\n | 2023 | 2024 | 2025\n"
    rows = "Metals\n" + "\n".join(f"metal{i} | {i}.1 | {i}.2 | {i}.3" for i in range(200))
    passage = passage_with("metal150", "Price of metal150 in 2024?", "prices.xls", heading + rows)
    assert passage.startswith(f"{heading}...\n")
    assert "metal150; 2023: 150.1; 2024: 150.2; 2025: 150.3" in passage


def test_a_row_is_found_by_a_question_without_spaces(passage_with):
    rows = [f"第{i}区 | {i} | {i * 2}" for i in range(150)]
    rows += ["東京都 | 14000000 | 2194", *(f"村{i} | {i} | {i * 2}" for i in range(50))]
    text = "Sheet: 人口\n都市 | 人口 | 面積\n" + "\n".join(rows)
    passage = passage_with("東京都", "東京都の人口は?", "cities.ods", text)
    assert "都市: 東京都; 人口: 14000000; 面積: 2194" in passage
    assert passage.count("都市: ") == 1


def test_only_the_rows_the_question_names_are_written_out(passage_with):
    shops = ["Blue Garage", "Red Garage", "Blue Bakery", "Tiny Hotel Porto"]
    text = "Sheet: Shops\nShop | Orders | Returns\n" + "\n".join(
        f"{shop} | {i} | {i * 2}" for i, shop in enumerate(shops)
    )
    passage = passage_with(
        "Red Garage", "Orders of Blue Garage and Tiny Hotel Porto?", "shops.xlsx", text
    )
    assert passage.split("\n")[2:] == [
        "Shop: Blue Garage; Orders: 0; Returns: 0",
        "Red Garage | 1 | 2",
        "Blue Bakery | 2 | 4",
        "Shop: Tiny Hotel Porto; Orders: 3; Returns: 6",
    ]


def test_wide_rows_do_not_flood_the_prompt(passage_with):
    heading = " | ".join(["Shop", *(f"Average weekly orders in region {i}" for i in range(10))])
    rows = [" | ".join([f"shop{i} Porto", *(str(i + n) for n in range(10))]) for i in range(90)]
    text = "\n".join(["Sheet: Wide", heading, *rows])
    passage = passage_with("Porto | ", "Which shops are in Porto?", "wide.xlsx", text)
    assert 0 < passage.count("Shop: ") < passage.count(" Porto")


@pytest.mark.parametrize(
    "filename, line",
    [
        ("notes.md", "town{i} | {i} | {i} | {i}"),
        ("notes.txt", "town{i},{i},{i},{i}"),
        ("notes.xlsx", "Remark {i} about town{i} and its houses"),
        ("no-heading.csv", "{i},town{i},{i}.5,{i}"),
    ],
)
def test_text_without_column_names_is_sent_as_it_is(passage_with, filename, line):
    text = "\n".join(["Sheet: Notes", *(line.format(i = i) for i in range(300))])
    text = text if filename.endswith(".xlsx") else text.partition("\n")[2]
    assert passage_with("town150", "town150", filename, text) in text


def test_a_sheet_of_two_columns_keeps_its_rows_under_the_heading(passage_with):
    text = "Sheet: Codes\nCode | Name\n" + "\n".join(f"c{i} | n{i}" for i in range(400))
    passage = passage_with("c300", "c300", "codes.xlsx", text)
    assert passage.startswith("Sheet: Codes\nCode | Name\n...\n")
    assert "c300 | n300" in passage


def test_a_row_of_several_lines_is_sent_as_it_is(passage_with):
    rows = [f'{i},shop{i},"first line\nsecond line of shop{i}, end",{i}' for i in range(150)]
    text = "\n".join(["id,name,note,orders", *rows])
    assert rows[120] in passage_with("shop120", "shop120", "notes.csv", text)
