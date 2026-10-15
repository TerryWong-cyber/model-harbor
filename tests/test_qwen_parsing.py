import unittest

from model_harbor.runtime.parsing import parse_qwen_tool_calls, split_qwen_reasoning


class QwenToolCallParserTest(unittest.TestCase):
    def test_splits_reasoning_with_explicit_opening_tag(self):
        reasoning, answer, status = split_qwen_reasoning(
            "<think>work it out</think>\n\n42",
            enable_thinking=True,
        )

        self.assertEqual(reasoning, "work it out")
        self.assertEqual(answer, "42")
        self.assertEqual(status, "parsed")

    def test_splits_reasoning_when_template_supplies_opening_tag(self):
        reasoning, answer, status = split_qwen_reasoning(
            "work it out</think>\n\n42",
            enable_thinking=True,
        )

        self.assertEqual(reasoning, "work it out")
        self.assertEqual(answer, "42")
        self.assertEqual(status, "parsed")

    def test_rejects_incomplete_thinking_as_final_answer(self):
        reasoning, answer, status = split_qwen_reasoning(
            "<think>unfinished reasoning",
            enable_thinking=True,
        )

        self.assertEqual(reasoning, "unfinished reasoning")
        self.assertEqual(answer, "")
        self.assertEqual(status, "missing_end_tag")

    def test_non_thinking_output_is_preserved(self):
        reasoning, answer, status = split_qwen_reasoning(
            "direct answer",
            enable_thinking=False,
        )

        self.assertEqual(reasoning, "")
        self.assertEqual(answer, "direct answer")
        self.assertEqual(status, "disabled")

    def test_parses_hermes_json_call(self):
        text, calls = parse_qwen_tool_calls(
            '<tool_call>{"name":"provider__tool","arguments":{"enabled":true}}</tool_call>'
        )

        self.assertEqual(text, "")
        self.assertEqual(
            calls,
            [{"name": "provider__tool", "arguments": {"enabled": True}}],
        )

    def test_parses_qwen35_xml_call_and_coerces_boolean(self):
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

        text, calls = parse_qwen_tool_calls(raw)

        self.assertEqual(text, "")
        self.assertEqual(
            calls,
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

    def test_preserves_unparseable_tool_markup_as_text(self):
        raw = "before <tool_call><broken></tool_call> after"

        text, calls = parse_qwen_tool_calls(raw)

        self.assertEqual(text, raw)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
