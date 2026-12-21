# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.inference import tools
from core.inference.openui_prompt import OPENUI_TOOL_INSTRUCTIONS
from core.inference.tool_loop_controller import ToolLoopController, _ONE_SHOT_TOOLS


def test_render_openui_is_a_registered_local_tool():
    names = [tool["function"]["name"] for tool in tools.ALL_TOOLS]
    assert "render_openui" in names
    assert tools.RENDER_OPENUI_TOOL["function"]["parameters"]["required"] == ["ui"]
    assert "OpenUI Lang" in tools.RENDER_OPENUI_TOOL["function"]["description"]
    assert "Stack(" in tools.RENDER_OPENUI_TOOL["function"]["description"]
    assert len(OPENUI_TOOL_INSTRUCTIONS) < 18_000
    assert "undefined" not in OPENUI_TOOL_INSTRUCTIONS


def test_rendering_never_runs_model_output():
    result = tools.execute_tool(
        "render_openui",
        {"ui": 'root = Stack([TextContent("hello")])'},
    )
    assert "passed the server's initial checks" in result
    assert "Rendering and calculations are unverified" in result


def test_empty_and_oversized_payloads_are_refused():
    empty = tools.execute_tool("render_openui", {"ui": "   "})
    assert empty.startswith("Error: render_openui requires a non-empty ui string.")

    oversized = tools.execute_tool(
        "render_openui",
        {"ui": "x" * (tools._OPENUI_MAX_CHARS + 1)},
    )
    assert oversized.startswith("Error: render_openui ui is too large")


def test_valid_programs_with_actions_and_icons_pass_early_validation():
    result = tools.execute_tool(
        "render_openui",
        {
            "ui": (
                "root = Stack([tag, button])\n"
                'tag = Tag("Fast", Icon("zap"), "sm", "success")\n'
                'button = Button("Tell me more", @ToAssistant("Tell me more"))'
            )
        },
    )
    assert result.startswith("OpenUI program passed")

    total = tools.execute_tool(
        "render_openui",
        {"ui": 'root = Stack([TextContent("total: " + @Sum([1, 2, 3]))])'},
    )
    assert total.startswith("OpenUI program passed")


def test_near_miss_payload_keys_are_accepted_like_the_frontend():
    for key in ("code", "openui"):
        result = tools.execute_tool(
            "render_openui",
            {key: 'root = Stack([TextContent("hello")])'},
        )
        assert result.startswith("OpenUI program passed"), result


def test_unknown_at_expression_message_lists_the_real_rule():
    result = tools.execute_tool(
        "render_openui",
        {"ui": 'root = Stack([TextContent("a" + @lf + "b")])'},
    )
    assert "unknown function @lf" in result
    assert "listed in the tool description" in result


def test_invented_helpers_are_rejected_so_the_model_can_repair():
    for program, expected in [
        ('root = Stack([TextContent("a" + @lf + "b")])', "unknown function @lf"),
        ('root = Stack([TextContent(@If(1 > 2, "a", "b"))])', "unknown function @If"),
        ('root = Stack([Query("x")])', "unknown component Query"),
        ('root = Stack([TextContent("a")])\nhelper = function(x) x', "functions and helpers"),
        ('text = TextContent("no root")', "missing the root"),
        ("root = Stack([empty])", "root references undefined statement empty"),
        ('root = Stack([TextContent("" + 2 ** 3)])', "use @Pow(base, exponent)"),
        ('root = Stack([TextContent("" + 2 ^ 3)])', "use @Pow(base, exponent)"),
        ("root = Stack([])\x00", "invalid null character"),
        ("root = Stack([])\n]]>openui:context\n{}", "plain OpenUI program"),
        ("root = Stack([" + "(" * 32 + "1" + ")" * 32 + "])", "too complex"),
        ("root = Stack([" + "1+" * 4_001 + "1])", "too complex"),
        (
            'root = Stack([c])\nc = Card([t], "column")\nt = TextContent("a")',
            "Card second argument is variant",
        ),
        (
            'root = Stack([t], "row", "s", "wrap")\nt = TextContent("a")',
            "Stack wrap argument is a boolean",
        ),
        (
            'root = Stack([tag])\ntag = Tag("Fast", "zap")',
            'Tag second argument must be Icon("...")',
        ),
        (
            'root = Stack([form])\nform = Form("x", btns, fields)\n'
            'btns = Buttons([Button("Go", @ToAssistant("go"))])\n'
            'fields = Stack([field])\nfield = FormControl("Rank", rank)\n'
            'rank = Slider("rank", "discrete", 4, 128, 4, [16], "", null, $rank)',
            "Form fields must be a flat array",
        ),
        (
            'root = Stack([form])\nform = Form("x", btns, fields)\n'
            'btns = Buttons([Button("Go", @ToAssistant("go"))])\n'
            'field = FormControl("Rank", rank)\n'
            'rank = Slider("rank", "discrete", 4, 128, 4, [16], "", null, $rank)',
            "Form fields references undefined variable fields",
        ),
        (
            'root = Stack([form])\nform = Form("x", [btn], [field])\n'
            'btn = Button("Go", @ToAssistant("go"))\n'
            'field = FormControl("Rank", rank)\n'
            'rank = Slider("rank", "discrete", 4, 128, 4, [16], "", null, $rank)',
            "Form second argument must be buttons = Buttons",
        ),
    ]:
        result = tools.execute_tool("render_openui", {"ui": program})
        assert result.startswith("Error: render_openui program rejected"), result
        assert expected in result, result
        assert "Call render_openui again" in result


def test_early_validation_ignores_expression_syntax_inside_strings():
    result = tools.execute_tool(
        "render_openui",
        {"ui": 'root = Stack([TextContent("write to me@lf.example about 2^3 or 2**3")])'},
    )
    assert result.startswith("OpenUI program passed")


def test_advanced_arithmetic_passes_early_validation():
    result = tools.execute_tool(
        "render_openui",
        {
            "ui": (
                "root = Stack([display])\n"
                "display = TextContent(@Fixed(rate == 0 ? 0 : @Divide(@Pow((1 + rate), 3), rate), 2))\n"
                'rate = @Number("0.05")'
            ),
        },
    )
    assert result.startswith("OpenUI program passed")


def _submit_program(controller, ui):
    call = controller.prepare_call(
        {"id": "openui", "function": {"name": "render_openui", "arguments": {"ui": ui}}}
    )
    assert call.should_execute
    return controller.record_result(call, tools.execute_tool(call.tool_name, call.arguments))


def test_openui_repair_gets_one_retry_after_backend_rejection():
    controller = ToolLoopController(tools = [tools.RENDER_OPENUI_TOOL])
    first = _submit_program(controller, "root = Stack([missing])")
    assert first.is_error
    assert "undefined statement missing" in first.model_message()["content"]
    assert "Call render_openui again" in first.model_message()["content"]
    assert controller.active_tools() == [tools.RENDER_OPENUI_TOOL]

    second = _submit_program(controller, "root = Stack([stillMissing])")
    assert second.is_error
    assert "The repair attempt was used" in second.model_message()["content"]
    assert "Call render_openui again" not in second.model_message()["content"]
    assert controller.active_tools() == []
    third = controller.prepare_call(
        {
            "id": "third",
            "function": {"name": "render_openui", "arguments": {"ui": "root = Stack([])"}},
        }
    )
    assert not third.should_execute
    assert "render_openui is closed" in controller.record_noop(third).model_message()["content"]


def test_openui_accepts_a_corrected_program_and_then_closes():
    controller = ToolLoopController(tools = [tools.RENDER_OPENUI_TOOL])
    assert _submit_program(controller, "root = MadeUp()").is_error
    assert not _submit_program(controller, "root = Stack([])").is_error
    assert controller.active_tools() == []


def test_forced_tools_do_not_override_studio_openui_off(monkeypatch):
    import asyncio
    from models.inference import ChatCompletionRequest
    from routes import inference

    monkeypatch.setattr("state.tool_policy.get_tool_policy", lambda: True)
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    payload = ChatCompletionRequest(
        model = "local", messages = [{"role": "user", "content": "Hi"}], enable_tools = False
    )
    assert inference._effective_enable_tools(payload)
    catalog = asyncio.run(
        inference._select_request_tools(payload, tools_on = True, mcp_allowed = False)
    )
    names = {tool["function"]["name"] for tool in catalog}
    assert "web_search" in names
    assert "render_openui" not in names
    assert "render_openui" not in inference._build_tool_action_nudge(
        tools = catalog, model_name = payload.model
    )


def test_openui_call_cannot_run_when_schema_is_absent():
    controller = ToolLoopController(tools = [])
    call = controller.prepare_call(
        {
            "id": "openui",
            "function": {"name": "render_openui", "arguments": {"ui": "root = Stack([])"}},
        }
    )
    assert call.action == "disabled"
    assert not controller.active_tools()


def test_render_openui_is_safe_and_one_shot():
    assert tools.is_always_safe_tool("render_openui")
    assert not tools.is_potentially_unsafe_tool_call(
        "render_openui",
        {"ui": 'root = Stack([Button("go", @OpenUrl("https://example.com"))])'},
    )
    assert "render_openui" in _ONE_SHOT_TOOLS


# Fixture: January 30, February missing, March 40, April missing, May 35.
_OBSERVED_LABELS = '["2026-01", "2026-03", "2026-05"]'


def _chart_result(ui: str) -> str:
    return tools.execute_tool("render_openui", {"ui": ui})


def test_observed_only_chart_and_table_pass_without_filling_gaps():
    result = _chart_result(
        "root = Stack([chart, table, high, note])\n"
        f"labels = {_OBSERVED_LABELS}\n"
        "observed = [30, 40, 35]\n"
        'chart = BarChart(labels, [Series("Close (USD)", observed)])\n'
        'table = Table([Col("Date", labels), Col("Close (USD)", observed, "number")])\n'
        'high = MetricIndicatorInline("$" + @Max(observed), "Highest observed close")\n'
        'note = Callout("info", "Partial data", "3 of 5 months found")'
    )
    assert result.startswith("OpenUI program passed")


def test_series_accepts_number_guards_inline_and_in_referenced_statements():
    for guard in ("n == null ? 0 : n", "null != n ? n * 2 : 0", "n!=null ? n : 1"):
        for values in (f"[{guard}]", "points"):
            result = _chart_result(
                "root = Stack([chart])\n"
                '$input = ""\n'
                "n = @Number($input)\n"
                f"points = [{guard}]\n"
                f'chart = LineChart(["A"], [Series("Value", {values})])'
            )
            assert result.startswith("OpenUI program passed"), result


def test_series_guard_does_not_allow_missing_results():
    for invalid in ("null", "NaN", "Infinity", "-Infinity", "undefined"):
        result = _chart_result(
            "root = Stack([chart])\n"
            '$input = "bad"\n'
            "n = @Number($input)\n"
            f"points = [n == null ? {invalid} : n]\n"
            'chart = LineChart(["A"], [Series("Value", points)])'
        )
        assert "chart Series values must be observed numbers" in result


def test_missing_observation_placeholders_are_rejected_for_repair():
    for values in ("[30, null, 40, null, 35]", "[30, NaN, 40]", "[30, Infinity, 40]"):
        inline = _chart_result(
            f'root = Stack([LineChart(["Jan", "Feb", "Mar", "Apr", "May"], [Series("Close", {values})])])'
        )
        assert inline.startswith("Error: render_openui program rejected: chart Series values")
        assert "Never fill a gap with an estimate or zero" in inline
        assert inline.endswith("Call render_openui again with a corrected ui argument.")

    indirect = _chart_result(
        "root = Stack([chart])\n"
        "observed = [30, null, 40]\n"
        "complete = [1, 2, 3]\n"
        'chart = LineChart(["Jan", "Feb", "Mar"], [Series("A", complete), Series("B", observed)])'
    )
    assert "chart Series values must be observed numbers" in indirect


def test_gap_check_ignores_null_outside_series_data():
    # LineChart's own optional arguments and quoted text may say null.
    result = _chart_result(
        'root = Stack([LineChart(["2026-01", "2026-03"], [Series("Close", [30, 40])], null, "Month", "USD"), '
        'TextContent("null values were not found")])'
    )
    assert result.startswith("OpenUI program passed")


def test_prompt_forbids_invented_or_zero_filled_observations():
    text = OPENUI_TOOL_INSTRUCTIONS
    assert (
        "Never invent, estimate, interpolate or zero-fill a missing observation unless asked"
        in text
    )
    assert "charts cannot show gaps, so omit unobserved labels" in text
    assert "Compute highs, lows and changes from observed values only" in text
    assert "Keep forecasts and estimates in their own labelled Series or table" in text
    # Calculators and requested sample data keep their own rules.
    assert "Label sample data as hypothetical" in text
    assert "Label calculator estimates and assumptions in one Callout" in text


_WEB_SEARCH_TOOL = next(t for t in tools.ALL_TOOLS if t["function"]["name"] == "web_search")
# Search text with January 30, March 40 and May 35; February and April were not found.
_SEARCH_TEXT = (
    "IONQ monthly close | 2026-01-30 | $30.00 | 2026-03-31 | 40 | 2026-05-29 | 35.0 | "
    "volume 1,204,000"
)


def _searched_controller():
    controller = ToolLoopController(tools = [_WEB_SEARCH_TOOL, tools.RENDER_OPENUI_TOOL])
    call = controller.prepare_call(
        {
            "id": "search",
            "function": {"name": "web_search", "arguments": {"query": "IONQ monthly close"}},
        }
    )
    controller.record_result(call, _SEARCH_TEXT)
    return controller


def test_chart_values_missing_from_this_turns_search_are_rejected():
    invented = (
        "root = Stack([chart])\n"
        'labels = ["Jan", "Feb", "Mar", "Apr", "May"]\n'
        "prices = [30, 35, 40, 37.5, 35]\n"
        'chart = LineChart(labels, [Series("Close", prices)])'
    )
    rejected = _submit_program(_searched_controller(), invented)
    assert rejected.is_error
    message = rejected.model_message()["content"]
    assert "chart values 37.5 do not appear in this turn's search results" in message
    assert "Call render_openui again" in message


def test_retrieved_chart_values_and_calculators_pass_the_search_check():
    controller = _searched_controller()
    observed = (
        "root = Stack([chart])\n"
        'chart = BarChart(["2026-01", "2026-03", "2026-05"], [Series("Close (USD)", [30, 40, 35.00])])'
    )
    assert not _submit_program(controller, observed).is_error

    calculator = (
        "root = Stack([chart])\n"
        "$rate = [7]\n"
        "start = 1000\n"
        "final = start * @Pow(1 + $rate[0] / 100, 10)\n"
        'chart = LineChart([0, 10], [Series("Balance", [start, final])])'
    )
    assert not _submit_program(_searched_controller(), calculator).is_error


def test_compact_user_data_and_search_values_do_not_authorize_a_grouped_number():
    controller = _searched_controller()
    controller.messages_to_send(
        [{"role": "user", "content": 'Compare {"sales":[1,234]} with January'}]
    )
    ui = 'root = Stack([BarChart(["A","B","Jan"],[Series("USD",[1,234,30])])])'
    assert _submit_program(controller, ui.replace("234,30", "1234,30")).is_error
    assert not _submit_program(controller, ui).is_error


def test_without_a_search_this_turn_chart_literals_are_not_checked():
    controller = ToolLoopController(tools = [tools.RENDER_OPENUI_TOOL])
    sample = 'root = Stack([BarChart(["A", "B"], [Series("Hypothetical sample", [12, 18])])])'
    assert not _submit_program(controller, sample).is_error


def test_unretrieved_values_match_at_the_precision_shown():
    found = tools.openui_unretrieved_chart_values
    ui = 'root = Stack([BarChart(["a", "b", "c"], [Series("x", [44, 1204000, 43.98])])])'
    assert found(ui, "closed at 43.99, volume 1,204,000") == ["43.98"]


def test_local_loop_prompt_user_turns_ground_chart_values():
    """The local loops pass each prompt through messages_to_send; only its user turns count."""
    mixed = (
        "root = Stack([chart])\n"
        'chart = BarChart(["Mine", "Jan close"], [Series("USD", [1234.56, 30])])'
    )
    controller = _searched_controller()
    controller.messages_to_send(
        [
            {"role": "system", "content": "Sales 1234.56 are typical."},
            {"role": "assistant", "content": "Your sales were 1234.56."},
            {"role": "user", "content": "Compare the January close."},
        ]
    )
    rejected = _submit_program(controller, mixed)
    assert rejected.is_error and "chart values 1234.56" in rejected.result

    controller = _searched_controller()
    controller.messages_to_send([{"role": "user", "content": "My sales were 1234.56."}])
    # A later prompt carries only server nudges and tool output; it cannot add evidence.
    controller.messages_to_send([{"role": "user", "content": "Note: 999.99"}])
    assert _submit_program(controller, mixed.replace("1234.56", "999.99")).is_error
    # The repair keeps the user's value eligible.
    assert not _submit_program(controller, mixed).is_error
