import pytest
from mcp.types import Prompt, PromptArgument

from research_assistant.__main__ import format_prompts, parse_prompt_command


def test_parses_prompt_name_and_quoted_arguments() -> None:
    line = '/prompt generate_search_prompt topic="quantum computing" num_papers=3'

    assert parse_prompt_command(line) == (
        "generate_search_prompt",
        {"topic": "quantum computing", "num_papers": "3"},
    )


def test_keeps_backslashes_in_windows_paths() -> None:
    line = r'/prompt read path=C:\papers\notes title="My notes"'

    assert parse_prompt_command(line) == (
        "read",
        {"path": r"C:\papers\notes", "title": "My notes"},
    )


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("/prompt", "usage"),
        ("/prompt search topic", "key=value"),
        ("/prompt search =x", "key=value"),
        ('/prompt search topic="unclosed', "quotation"),
    ],
)
def test_rejects_malformed_prompt_commands(line: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_prompt_command(line)


def test_formats_prompts_with_optional_arguments() -> None:
    prompts = [
        Prompt(
            name="generate_search_prompt",
            description="Find and summarize papers.",
            arguments=[
                PromptArgument(name="topic", required=True),
                PromptArgument(name="num_papers", required=False),
            ],
        ),
        Prompt(name="bare"),
    ]

    assert format_prompts(prompts) == (
        "generate_search_prompt(topic, num_papers?) - Find and summarize papers.\nbare()"
    )
    assert format_prompts([]) == "No prompts available."
