import pytest

from model_harbor.runtime.parsing import parse_qwen_tool_calls, split_qwen_reasoning


@pytest.mark.parametrize(
    "raw, thinking, expected",
    [
        ("<think>work it out</think>\n\n42", True, ("work it out", "42", "parsed")),
        ("work it out</think>\n\n42", True, ("work it out", "42", "parsed")),
        ("<think>unfinished reasoning", True, ("unfinished reasoning", "", "missing_end_tag")),
        ("direct answer", False, ("", "direct answer", "disabled")),
    ],
)
def test_split_qwen_reasoning(raw, thinking, expected):
    assert split_qwen_reasoning(raw, enable_thinking=thinking) == expected


def test_parses_hermes_json_call():
    raw = '<tool_call>{"name":"provider__tool","arguments":{"enabled":true}}</tool_call>'
    assert parse_qwen_tool_calls(raw) == (
        "",
        [{"name": "provider__tool", "arguments": {"enabled": True}}],
    )


def test_parses_qwen35_xml_call_and_coerces_boolean():
    raw = """<tool_call>
<function=image_translation__translate_image_from_oss>
<parameter=bucket>
marketing
</parameter>
<parameter=image_key>
posters/launch.jpg
</parameter>
<parameter=language>
zh_en
</parameter>
<parameter=segment>
True
</parameter>
</function>
</tool_call>"""
    assert parse_qwen_tool_calls(raw) == (
        "",
        [
            {
                "name": "image_translation__translate_image_from_oss",
                "arguments": {
                    "bucket": "marketing",
                    "image_key": "posters/launch.jpg",
                    "language": "zh_en",
                    "segment": True,
                },
            }
        ],
    )


def test_preserves_unparseable_tool_markup_as_text():
    raw = "before <tool_call><broken></tool_call> after"
    assert parse_qwen_tool_calls(raw) == (raw, [])
