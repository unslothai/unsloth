# SPDX-License-Identifier: AGPL-3.0-only
from core.inference import tools


def test_structured_and_formatted_chart_evidence():
    for evidence, claims, missing in [
        ('{"y":[1,234,567]}', "1,234,567,1234567", ["1234567"]),
        ("User [-4,123.45] and $1,234.56", "-4,123.45,1234.56,1,234.56", ["1", "234.56"]),
        ('{"a":"price \\"$1,234\\"","b":[5,678]}', "1234,1,234,5,678", ["1", "234"]),
        ("[1.25e3,-2E-2,3e+2]", "1250,-0.02,300,1.25,2", ["1.25", "2"]),
        ("[1000,2]", "1e3,3e2", ["3e2"]),
        ("[1,234,NaN]", "1,234", ["1", "234"]),
        ("[1e-9999]", "0", ["0"]),
        ("[9007199254740992]", "9007199254740993", ["9007199254740993"]),
        ("[1.00000000000000001]", "1.00000000000000002", ["1.00000000000000002"]),
        ("[2.675, -0.135]", "2.68,-0.14,2.67", ["2.67"]),
        ("[1e999,5]", "5,1,999", ["1", "999"]),
        ("0", "1e-9999,1e999", ["1e-9999", "1e999"]),
        ("[null,false,7,7,123]", "7,7,123,0,1,0", ["0", "1"]),
        ("[1,234,", "1,234", ["1", "234"]),
        ("volume 1,204,000 and -3.5%", "1204000,-3.5,204,3.5", ["204", "3.5"]),
    ]:
        ui = f'root = Stack([BarChart(["a"],[Series("x",[{claims}])])])'
        assert tools.openui_unretrieved_chart_values(ui, evidence) == missing


def test_search_and_user_are_separate_evidence_fragments():
    from core.inference.tool_loop_controller import _openui_unretrieved_chart_values as check

    args = {"ui": 'root = Stack([BarChart(["a","b","c"],[Series("x",[1,234,5678])])])'}
    assert check(args, ["price $5,678", '{"y":[1,234]}']) == []
    assert check(args, ["[1,234,", "5678]"]) == ["1", "234"]
