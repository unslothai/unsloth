# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from itertools import count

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

    knowledge_bases = count(1)

    def ask(
        row,
        query,
        filename,
        text,
        find = tool.search_knowledge_base_with_sources,
        **options,
    ):
        kb = f"k{next(knowledge_bases)}"
        scope = store.kb_scope(kb)
        chunks = chunking.chunk_pages(
            [Page(text = text)], max_tokens = 200, overlap = 20, count = lambda t: len(t) // 4
        )
        store.create_document(rag_conn, scope = scope, filename = filename, sha256 = "h", document_id = kb)
        store.add_chunks(rag_conn, scope, kb, chunks, [[1.0] for _ in chunks])
        store.set_document_status(rag_conn, kb, "completed", num_chunks = len(chunks))
        rendered, sources = find(query = query, scope_kb_id = kb, top_k = 5, mode = "lexical", **options)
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


def test_marks_that_split_a_csv_equally_give_no_names(passage_with):
    heading = "Car;Engine, L;Power, kW;Weight, kg"
    rows = [f"model{i};2,8;132,0;{i},0" for i in range(200)]
    text = "\n".join([heading, *rows])
    assert rows[150] in passage_with("model150", "Power of model150?", "cars.csv", text)
    whole = [f"model{i};2;132;{i}" for i in range(200)]
    passage = passage_with(
        "model150", "Power of model150?", "cars.csv", "\n".join([heading, *whole])
    )
    assert "Car: model150; Engine, L: 2; Power, kW: 132; Weight, kg: 150" in passage


def test_a_mark_inside_a_quoted_name_does_not_hide_the_names(passage_with):
    text = "\n".join(
        ['"Last, first name";Orders;Returns', *(f"Ann{i};{i};{i * 2}" for i in range(200))]
    )
    passage = passage_with("Ann150", "Orders of Ann150?", "people.csv", text)
    assert "Last, first name: Ann150; Orders: 150; Returns: 300" in passage


@pytest.mark.parametrize("first", ["n/a | n/a", "closed | pending"])
def test_a_first_row_without_numbers_is_not_a_second_heading_line(passage_with, first):
    rows = "\n".join(f"shop{i} | North | {i} | {i * 2}" for i in range(200))
    text = f"Sheet: Shops\nShop |  | Orders | Returns\nBlue Garage | North | {first}\n{rows}"
    passage = passage_with("shop150", "Orders of shop150?", "shops.xlsx", text)
    assert "Blue Garage" not in passage
    if first == "n/a | n/a":
        assert "Shop: shop150; North; Orders: 150; Returns: 300" in passage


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


def test_a_row_cut_at_the_end_of_a_passage_is_sent_as_it_is(passage_with):
    heading = " | ".join(["Shop", *(f"C{i}" for i in range(60))])
    rows = [" | ".join([f"shop{i}", *["3"] * 60]) for i in range(12)]
    row = " | ".join(["Blue Garage", *["123 456 789.01"] * 60])
    text = "\n".join(["Sheet: Wide", heading, *rows, row])
    passage = passage_with("Blue Garage", "Sales of Blue Garage?", "wide.xlsx", text)
    assert "\nBlue Garage | 123 456 789.01 | " in passage and passage.endswith(" | 123")


def test_wide_rows_do_not_flood_the_prompt(passage_with):
    heading = " | ".join(["Shop", *(f"Weekly orders {i}" for i in range(10))])
    rows = [" | ".join([f"shop{i} Porto", *(str(i + n) for n in range(10))]) for i in range(90)]
    text = "\n".join(["Sheet: Wide", heading, *rows])
    passage = passage_with("Porto | ", "Which shops are in Porto?", "wide.xlsx", text)
    assert 0 < passage.count("Shop: ") < passage.count(" Porto")


def test_a_row_too_wide_to_write_out_is_sent_as_it_is(passage_with):
    heading = " | ".join(
        ["Shop", *(f"Average weekly orders in region {i} of all" for i in range(99))]
    )
    rows = [" | ".join([f"shop{i}", *(str(n % 10) for n in range(99))]) for i in range(40)]
    text = "\n".join(["Sheet: Wide", heading, *rows])
    assert rows[30] in passage_with("shop30", "Orders of shop30?", "wide.xlsx", text)


@pytest.mark.parametrize(
    "filename, line",
    [
        ("notes.md", "town{i} | {i} | {i} | {i}"),
        ("notes.txt", "town{i},{i},{i},{i}"),
        ("notes.xlsx", "Remark {i} about town{i} and its houses"),
        ("no-heading.csv", "{i},town{i},{i}.5,{i}"),
        ("words.csv", "town{i},ciudad{i},ville{i}"),
        ("log.csv", "2026-12-01 09:{i},INFO,town{i},started"),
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


def test_a_line_of_a_longer_csv_row_is_not_a_row(passage_with):
    fill = "\n".join(f"shop{i},ok,{i}" for i in range(60))
    broken = 'Blue Garage,"Moved from\nRed Garage, last month",10'
    text = f"Shop,Note,Orders\n{fill}\n{broken}\nRed Garage,open,7\n{fill}"
    passage = passage_with("Red Garage", "Orders of Red Garage?", "shops.csv", text)
    assert broken in passage
    assert "Shop: Red Garage; Note: open; Orders: 7" in passage


def test_a_csv_heading_of_several_lines_gives_no_names(passage_with):
    rows = [f"{i},Alice{i},{i}000,{i}" for i in range(200)]
    text = "\n".join(['Age,"Employee\nFirst, last name",Salary,Bonus', *rows])
    assert "\n" + rows[150] in passage_with("Alice150", "Age of Alice150?", "staff.csv", text)


def test_numbers_with_an_exponent_show_where_a_table_starts(passage_with):
    rows = "\n".join(f"shop{i},{i},{i * 2}" for i in range(150))
    staff = "\n".join(f"Alice{i},{i}e5,2e4" for i in range(150))
    text = f"Shop,Orders,Returns\n{rows}\nEmployee,Salary,Bonus\n{staff}"
    assert "Alice140,140e5,2e4" in passage_with("Alice140", "Salary of Alice140?", "s.csv", text)


def test_a_quote_never_closed_does_not_stop_the_search(passage_with):
    fill = "\n".join(f"shop{i},ok,{i}" for i in range(12000))
    text = f'Shop,Note,Orders\nRed Garage,open,7\nBlue Garage,"new,8\n{fill}'
    assert "\nshop9000,ok,9000" in passage_with("shop9000", "shop9000", "shops.csv", text)


@pytest.mark.parametrize(
    "row",
    [
        "Blue Garage | Moved from\nRed Garage, last month | 7 | 8 | 9",
        "Blue Garage | Moved from\nRed Garage, last month | 7 | 8",
        "Blue Garage | Moved from\nthe old\nRed Garage, last month | 7 | 8",
        "Red Garage | North | East | 7 | 8 | 9",
        "Red Garage | North | East | 7 | 8",
        "Red Garage | Zone 1 | Zone 2 | 7 | 8",
        "Blue\nRed Garage | fine | 7 | 8 | 9",
    ],
)
def test_marks_inside_a_cell_do_not_shift_the_names(passage_with, row):
    fill = "\n".join(f"shop{i} | fine | {i} | {i + 1} | {i + 2}" for i in range(100))
    text = f"Sheet: Week\nShop | Note | Mon | Tue | Wed\n{fill}\n{row}\n{fill}"
    assert row in passage_with("Red Garage", "Red Garage on Monday?", "week.xlsx", text)


@pytest.mark.parametrize(
    "heading, row",
    [
        ("Shop | Contact\nEmail | Orders | Returns", "Red Garage | red@shop | 10 | 2"),
        ("Shop | Contact\nor\nEmail | Orders | Returns", "Red Garage | red@shop | 10 | 2"),
        ("Shop | Contact\nEmail | Status", "Red Garage | red@shop | open"),
    ],
)
@pytest.mark.parametrize("above", ["", "Shop | Orders | Returns | Costs\nshop0 | 1 | 2 | 3\n"])
def test_a_heading_cut_by_a_line_break_gives_no_names(passage_with, above, heading, row):
    fill = "\n".join(row.replace("Red Garage", f"shop{'abcdefghij'[i % 10]}") for i in range(90))
    text = f"Sheet: Shops\n{above}{heading}\n{fill}\n{row}"
    assert row in passage_with("Red Garage", "Red Garage", "shops.xlsx", text)


def test_blank_last_columns_do_not_hide_the_names(passage_with):
    rows = "\n".join(f"shop{i} | {i} | {i + 1}" for i in range(200))
    text = f"Sheet: Year\nShop | Jan | Feb | Mar | Apr\n{rows}"
    passage = passage_with("shop150", "shop150 in January?", "year.xlsx", text)
    assert "Shop: shop150; Jan: 150; Feb: 151" in passage


def test_a_last_column_without_a_name_does_not_hide_the_others(passage_with):
    rows = "\n".join(f"shop{i} | {i} | {i + 1} | fine" for i in range(200))
    text = f"Sheet: Shops\nShop | Orders | Returns\n{rows}"
    passage = passage_with("shop150", "Orders of shop150?", "shops.xlsx", text)
    assert "Shop: shop150; Orders: 150; Returns: 151; fine" in passage


def test_a_table_further_down_uses_its_own_column_names(passage_with):
    rows = [f"shop{i} | {i} | {i * 2}" for i in range(150)]
    later = [row.replace("shop", "store") for row in rows]
    text = "\n".join(
        ["Sheet: Shops", "Shop | Orders | Returns", *rows, "Shop | Revenue | Costs", *later]
    )
    passage = passage_with("store140", "Revenue of store140?", "shops.xlsx", text)
    assert passage.startswith("Shop | Revenue | Costs\n...\n")
    assert "Shop: store140; Revenue: 140; Costs: 280" in passage
    passage = passage_with("shop149", "Orders of shop149?", "shops.xlsx", text)
    assert "Shop: shop149; Orders: 149; Returns: 298" in passage


@pytest.mark.parametrize(
    "heading", ["Employee | Salary | Bonus", "Staff\nName | Town | Age", "Name | 2025 | 2026"]
)
def test_rows_below_an_unrelated_heading_are_not_given_the_first_names(passage_with, heading):
    rows = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    staff = "\n".join(f"Ann{i} | {i + 900} | {i}" for i in range(150))
    text = f"Sheet: Shops\nShop | Orders | Returns\n{rows}\n{heading}\n{staff}"
    assert passage_with("Ann140", "Salary of Ann140?", "shops.xlsx", text) in text


@pytest.mark.parametrize(
    "remark", ["n/a | n/a", "closed | n/a", "#N/A | #REF!", "closed | closed", "2039 | 2071"]
)
def test_a_row_without_numbers_does_not_end_the_table(passage_with, remark):
    rows = [f"shop{i} | {i} | {i * 2}" for i in range(200)]
    rows[50] = f"shop50 | {remark}"
    text = "\n".join(["Sheet: Shops", "Shop | Orders | Returns", *rows])
    passage = passage_with("shop150", "Orders of shop150?", "shops.xlsx", text)
    assert "Shop: shop150; Orders: 150; Returns: 300" in passage


def test_words_below_numbers_are_not_given_their_names(passage_with):
    rows = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    staff = "\n".join(f"Ann{i} | {i} | Engineer" for i in range(150))
    text = f"Sheet: S\nShop | Orders | Returns\n{rows}\nEmployee | Age | Role\n{staff}"
    assert "\nAnn140 | 140 | Engineer\n" in passage_with("Ann140", "Age of Ann140?", "s.xlsx", text)


def test_missing_values_and_years_below_numbers_are_named(passage_with):
    rows = [f"shop{i} | {i} | {i * 2} | {i}" for i in range(200)]
    rows[150] = "shop150 | 2039 | n/a | 12 kg"
    text = "\n".join(["Sheet: Shops", "Shop | Orders | Returns | Weight", *rows])
    passage = passage_with("shop150", "Orders of shop150?", "shops.xlsx", text)
    assert "Shop: shop150; Orders: 2039; Returns: n/a; Weight: 12 kg" in passage


def test_a_later_table_with_one_column_of_numbers_ends_the_first(passage_with):
    people = "\n".join(f"Ann{i} | ann{i}@x | {i}" for i in range(150))
    goods = "\n".join(f"product{i} | SKU{i} | {i + 1000}" for i in range(150))
    text = f"Sheet: S\nCustomer | Email | Age\n{people}\nProduct | SKU | Price\n{goods}"
    row = "product90 | SKU90 | 1090"
    assert row in passage_with("product90", "Price of product90?", "s.xlsx", text)


def test_a_remark_that_other_rows_have_does_not_end_the_table(passage_with):
    rows = [f"shop{i} | Porto | {i}" for i in range(200)]
    rows[40], rows[90] = "shop40 | Porto | closed", "shop90 | Faro | closed"
    text = "\n".join(["Sheet: Shops", "Shop | Town | Orders", *rows])
    passage = passage_with("shop150", "Orders of shop150?", "shops.xlsx", text)
    assert "Shop: shop150; Town: Porto; Orders: 150" in passage


def test_a_row_cut_in_its_middle_gets_no_names_beside_a_column_of_words(passage_with):
    fill = "\n".join(f"shop{i} | fine | {i} | {i + 1} | open" for i in range(100))
    row = "Blue Garage | Moved from\nthe old\nRed Garage, last month | 7 | 8 | open"
    text = f"Sheet: S\nShop | Note | Mon | Tue | Status\n{fill}\n{row}\n{fill}"
    assert row in passage_with("Red Garage", "Red Garage on Monday?", "s.xlsx", text)


def test_a_note_of_several_lines_keeps_the_names(passage_with):
    rows = "\n".join(f"shop{i} | {i} | {i * 2} | first line\nsecond line" for i in range(150))
    text = f"Sheet: Shops\nShop | Orders | Returns | Note\n{rows}"
    passage = passage_with("shop140", "Orders of shop140?", "shops.xlsx", text)
    assert "Shop: shop140; Orders: 140; Returns: 280; Note: first line\nsecond line" in passage


def test_a_later_table_of_amounts_with_units_ends_the_first(passage_with):
    rows = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    beams = "\n".join(f"beam{i} | {i + 1} kg | 4 m" for i in range(150))
    text = f"Sheet: S\nShop | Orders | Returns\n{rows}\nProduct | Weight | Length\n{beams}"
    row = "beam90 | 91 kg | 4 m"
    assert row in passage_with("beam90", "Weight of beam90?", "s.xlsx", text)


def test_amounts_and_addresses_do_not_end_their_own_table(passage_with):
    streets = ["12 Main Street", "Oak Road"]
    rows = "\n".join(f"shop{i} | {streets[i % 2]} | {i + 1} kg | {i} m" for i in range(200))
    text = f"Sheet: S\nShop | Street | Weight | Length\n{rows}"
    passage = passage_with("shop150", "Weight of shop150?", "s.xlsx", text)
    assert "Shop: shop150; Street: 12 Main Street; Weight: 151 kg; Length: 150 m" in passage


def test_a_first_row_with_missing_values_is_not_a_csv_heading(passage_with):
    rows = [f"shop{i},{i},{i * 2}" for i in range(200)]
    text = "\n".join(["Blue Garage,N/A,N/A", *rows])
    assert passage_with("shop150", "Orders of shop150?", "shops.csv", text) in text


@pytest.mark.parametrize(
    "heading",
    ['Employee,Salary,"Bonus\nin euros"', 'Employee,Salary,Bonus\n"Ann\nLee",5,6'],
)
def test_a_line_break_does_not_hide_where_a_table_starts(passage_with, heading):
    shops = "\n".join(f"shop{i},{i},{i * 2}" for i in range(150))
    staff = "\n".join(f"Bob{i},{i + 900},{i}" for i in range(150))
    text = f"Shop,Orders,Returns\n{shops}\n{heading}\n{staff}"
    assert "\nBob90,990,90" in passage_with("Bob90", "Salary of Bob90?", "s.csv", text)


def test_counts_that_look_like_the_years_above_them_are_no_heading(passage_with):
    rows = [f"shop{i} | {i} | {i * 2}" for i in range(200)]
    rows[50] = "Red Garage | 2025 | 2030"
    text = "\n".join(["Sheet: Sales", "Shop | 2025 | 2026", *rows])
    passage = passage_with("shop150", "Sales of shop150?", "sales.xlsx", text)
    assert "Shop: shop150; 2025: 150; 2026: 300" in passage


def test_missing_values_do_not_hide_where_a_table_starts(passage_with):
    shops = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    staff = "\n".join(f"Ann{i} | {i + 900 if i > 5 else 'n/a'} | n/a" for i in range(150))
    text = f"Sheet: S\nShop | Orders | Returns\n{shops}\nEmployee | Salary | Bonus\n{staff}"
    row = "Ann90 | 990 | n/a"
    assert row in passage_with("Ann90", "Salary of Ann90?", "s.xlsx", text)


def test_a_later_table_of_dates_ends_the_first(passage_with):
    shops = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    staff = "\n".join(f"Ann{i} | 1990-01-{i % 28 + 1:02} | 2025-01-01" for i in range(150))
    text = f"Sheet: S\nShop | Orders | Returns\n{shops}\nEmployee | Born | Started\n{staff}"
    row = "Ann90 | 1990-01-07 | 2025-01-01"
    assert row in passage_with("Ann90", "When did Ann90 start?", "s.xlsx", text)


def test_a_first_row_of_dates_is_no_heading(passage_with):
    rows = "\n".join(f"Ann{i} | 1990-01-{i % 28 + 1:02} | 2025-01-01" for i in range(150))
    text = f"Sheet: S\nEmployee\n{rows}"
    assert passage_with("Ann90", "When did Ann90 start?", "s.xlsx", text) in text


def test_a_later_table_of_phone_numbers_is_not_given_the_first_names(passage_with):
    shops = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    staff = "\n".join(f"Ann{i} | 020-7123-1{i:03} | 020-7234-1{i:03}" for i in range(150))
    text = f"Sheet: S\nShop | Orders | Returns\n{shops}\nEmployee | Work | Home\n{staff}"
    row = "Ann90 | 020-7123-1090 | 020-7234-1090"
    assert passage_with("Ann90", "Phone of Ann90?", "s.xlsx", text) in text and row in text


@pytest.mark.parametrize("cells", ["{i} kg | 4 m", "1990-01-01 | 2025-01-01"])
def test_words_below_amounts_or_dates_are_not_given_their_names(passage_with, cells):
    items = "\n".join(f"item{i} | " + cells.format(i = i + 1) for i in range(150))
    staff = "\n".join(f"Ann{i} | Paris | Engineer" for i in range(150))
    text = f"Sheet: S\nItem | First | Second\n{items}\nEmployee | City | Role\n{staff}"
    passage = passage_with("Ann90", "City of Ann90?", "s.xlsx", text)
    assert "\nAnn90 | Paris | Engineer\n" in passage
    named = "Item: item140; First: " + cells.format(i = 141).replace(" | ", "; Second: ")
    assert named in passage_with("item140", "First of item140?", "s.xlsx", text)


def test_a_last_column_filled_now_and_then_is_named(passage_with):
    rows = [f"shop{i} | {i} | {i * 2}" for i in range(200)]
    rows[150] += " | 7"
    text = "\n".join(["Sheet: S", "Shop | Orders | Returns | Refunds", *rows])
    passage = passage_with("shop150", "Refunds of shop150?", "s.xlsx", text)
    assert "Shop: shop150; Orders: 150; Returns: 300; Refunds: 7" in passage


@pytest.mark.parametrize("cells", ["2000 | 2050", "~990 | ≤70", "- $990 | - $70"])
def test_numbers_like_years_or_estimates_show_where_a_table_starts(passage_with, cells):
    shops = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(150))
    staff = "\n".join(f"Ann{i} | {cells}" for i in range(150))
    text = f"Sheet: S\nShop | Orders | Returns\n{shops}\nEmployee | Salary | Bonus\n{staff}"
    assert f"Ann90 | {cells}" in passage_with("Ann90", "Salary of Ann90?", "s.xlsx", text)


def test_rows_of_years_or_estimates_do_not_end_their_own_table(passage_with):
    rows = "\n".join(f"firm{i} | {1950 + i % 60} | {1951 + i % 60} | ~{i}" for i in range(200))
    text = f"Sheet: S\nFirm | Founded | Sold | Staff\n{rows}"
    passage = passage_with("firm150", "Staff of firm150?", "s.xlsx", text)
    assert "Firm: firm150; Founded: 1980; Sold: 1981; Staff: ~150" in passage


def test_a_csv_of_amounts_with_units_is_named(passage_with):
    text = "\n".join(["Beam,Weight,Length", *(f"beam{i},{i + 1} kg,4 m" for i in range(200))])
    passage = passage_with("beam150", "Weight of beam150?", "beams.csv", text)
    assert "Beam: beam150; Weight: 151 kg; Length: 4 m" in passage


def test_a_first_row_of_estimates_is_no_heading(passage_with):
    text = "Sheet: Beams\n" + "\n".join(f"beam{i} | ~{i + 100} | ≤{i + 10}" for i in range(200))
    assert passage_with("beam150", "Weight of beam150?", "s.xlsx", text) in text


def test_a_first_row_of_years_is_no_heading(passage_with):
    rows = "\n".join(f"firm{i} | {1950 + i % 60} | {1951 + i % 60}" for i in range(200))
    text = f"Sheet: Firms\n{rows}"
    assert passage_with("firm150", "When was firm150 sold?", "s.xlsx", text) in text


def test_dates_are_column_names_over_numbers_and_values_in_rows(passage_with):
    rows = "\n".join(f"shop{i} | 2026-03-{i % 28 + 1:02} | {i} | {i * 2}" for i in range(200))
    text = f"Sheet: S\nShop | Opened | 2026-01-01 | 2026-02-01\n{rows}"
    passage = passage_with("shop150", "Sales of shop150?", "s.xlsx", text)
    assert "Shop: shop150; Opened: 2026-03-11; 2026-01-01: 150; 2026-02-01: 300" in passage


@pytest.mark.parametrize("cell", ["{i}", "{i} kg", "2026-01-01", "2020"])
def test_numbers_under_a_cover_line_are_not_given_names(passage_with, cell):
    row = "asset{i} | " + " | ".join([cell] * 5)
    rows = "\n".join(row.format(i = i) for i in range(200))
    text = f"Sheet: E3\nPREPARED BY: Ada |  |  |  |  | COMPANY 7\n{rows}"
    assert row.format(i = 150) in passage_with("asset150", "asset150", "e3.xls", text)


def test_small_words_do_not_write_out_a_row(passage_with):
    rows = "\n".join(f"shop{i} | {i} | {i * 2}" for i in range(20))
    text = f"Sheet: Shops\nShop | Orders | Returns\n{rows}\nIsle of the Sun | 7 | 8"
    question = "What is the best of the orders?"
    assert "Isle of the Sun | 7 | 8" in passage_with("Isle", question, "shops.xlsx", text)


def test_a_shortened_attachment_keeps_the_row_asked_for(rag_conn, monkeypatch):
    from core.inference import tools
    from core.rag import embeddings

    monkeypatch.setattr(embeddings, "encode", lambda texts, **_: [[1.0] for _ in texts])
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: 1)
    scope = store.thread_scope("t")
    chunks = chunking.chunk_pages(
        [Page(text = ORDERS)], max_tokens = 200, overlap = 20, count = lambda t: len(t) // 4
    )
    store.create_document(
        rag_conn, scope = scope, filename = "orders.xlsx", sha256 = "h", document_id = "d", thread_id = "t"
    )
    store.add_chunks(rag_conn, scope, "d", chunks, [[1.0] for _ in chunks])
    store.set_document_status(rag_conn, "d", "completed", num_chunks = len(chunks))
    document, _ = tool.whole_document_context(scope_thread_id = "t", max_tokens = 10**6)
    question = [{"role": "user", "content": "How many orders has shop150?"}]
    excerpt = tools.document_excerpt(document, question, {"thread_id": "t", "mode": "lexical"})
    assert "shop150 | 450 | 150 | 3" in excerpt


@pytest.mark.parametrize("long", [True, False])
def test_project_sheets_beside_an_attachment(rag_conn, monkeypatch, long):
    from core.inference import tools
    from core.rag import config, embeddings

    monkeypatch.setattr(embeddings, "encode", lambda texts, **_: [[1.0] for _ in texts])
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: 1)
    monkeypatch.setattr(config, "WHOLE_DOC_MAX_TOKENS", 500 if long else 10**6)
    files = {
        "t": (store.thread_scope("t"), "notes.txt", "shop150 is a shop in Porto.\n" * 200),
        "p": (store.project_scope("p"), "orders.xlsx", ORDERS),
    }
    for name, (scope, filename, text) in files.items():
        chunks = chunking.chunk_pages(
            [Page(text = text)], max_tokens = 200, overlap = 20, count = lambda t: len(t) // 4
        )
        store.create_document(
            rag_conn, scope = scope, filename = filename, sha256 = name, document_id = name
        )
        store.add_chunks(rag_conn, scope, name, chunks, [[1.0] for _ in chunks])
        store.set_document_status(rag_conn, name, "completed", num_chunks = len(chunks))
    question = [{"role": "user", "content": "How many orders has shop150?"}]
    scope = {"thread_id": "t", "project_id": "p", "mode": "lexical"}

    def room(messages):
        return 10**6 - sum(len(str(m.get("content") or "")) // 4 for m in messages)

    built = tools.build_rag_autoinject(question, scope, prompt_room = room)
    sent = built["messages"][1]["content"]
    assert bool(built.get("long")) == long
    assert ("Customer: shop150; Orders: 450" in sent) != long
    if long:
        excerpt = tools.document_excerpt(sent, question, scope)
        assert "notes.txt" in excerpt and "orders.xlsx" in excerpt


@pytest.mark.parametrize(
    "row",
    ['Anna {i},Rome,"1,{i}.50",{p}%', "Anna {i},Rome,${i}.00,{p} %", "Anna {i},Rome,{i} kg,€{p}.5"],
)
def test_rows_with_amounts_are_not_split_one_by_one(passage_with, monkeypatch, row):
    from core.rag import sheet_rows

    split, cells = [], sheet_rows._cells
    monkeypatch.setattr(sheet_rows, "_cells", lambda *a: split.append(a) or cells(*a))
    rows = [row.format(i = i, p = i % 90 + 1) for i in range(100, 900)]
    text = "Name,Town,Amount,Share\n" + "\n".join(rows)
    passage = passage_with("Anna 800;", "How much did Anna 800 pay?", "pay.csv", text)
    assert "Name: Anna 800; Town: Rome; Amount: " in passage
    assert len(split) < 200


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|", None])
def test_only_amounts_are_recognised_without_splitting_the_row(delimiter):
    from core.rag import sheet_rows

    amounts = ["5", "-5.25", "$12.00", "12%", "12 %", "5 kg", "€3", "2019 kg", "2019.5"]
    others = ["2019", "open", "2025-01-02", "10:30", "5. kg", "5_x", "12 months", "n/a", ""]
    others += ["note 5", "K-12", "$2019 to $2020", "5 or 6", "5|6", '"5" 6']
    found = re.compile(sheet_rows._amount_in_row(delimiter))
    mark = delimiter or " | "
    for cell in [*amounts, *others]:
        for line in (cell, mark.join([cell, "open"]), mark.join(["Anna", '"a"', cell, "open"])):
            held = any(map(sheet_rows._is_amount, sheet_rows._cells(line, delimiter)))
            assert held or not found.match(line), (delimiter, line)
            assert found.match(line) or cell not in amounts, (delimiter, line)
    if delimiter:
        assert found.match(f'"Rome{delimiter} Italy"{delimiter}"1,234.50"')
        assert not found.match(f'"Rome{delimiter}5{delimiter}Italy"{delimiter}open')


def test_a_question_reads_the_names_of_an_attached_sheet_once(rag_conn, monkeypatch):
    from core.inference import tools
    from core.rag import config, embeddings

    monkeypatch.setattr(embeddings, "encode", lambda texts, **_: [[0.0, 1.0] for _ in texts])
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: 2)
    monkeypatch.setattr(config, "WHOLE_DOC_MAX_TOKENS", 500)
    scope = store.thread_scope("t")
    chunks = chunking.chunk_pages(
        [Page(text = ORDERS)], max_tokens = 200, overlap = 20, count = lambda t: len(t) // 4
    )
    store.create_document(
        rag_conn, scope = scope, filename = "orders.xlsx", sha256 = "h", document_id = "d", thread_id = "t"
    )
    near = [[1.0, float("shop150 " in c.text)] for c in chunks]
    store.add_chunks(rag_conn, scope, "d", chunks, near)
    store.set_document_status(rag_conn, "d", "completed", num_chunks = len(chunks))
    parsed, named = [], tool.with_column_names
    monkeypatch.setattr(tool, "with_column_names", lambda *a: parsed.append(a) or named(*a))
    question = [
        {"role": "user", "content": "Summarize the attached document for shop150 and its orders"}
    ]
    scope = {"thread_id": "t", "autoinject": False, "context_length": 3000}
    built = tools.build_rag_autoinject(question, scope)
    assert "Customer: shop150; Orders: 450" in built["messages"][1]["content"]
    assert len(parsed) == 1
