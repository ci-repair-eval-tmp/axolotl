"""Shared tool calling payload data for chat template tokenizer tests"""

from typing import Optional


def multiples_tool() -> dict:
    """Build a fresh copy of the ``multiples`` tool definition."""
    return {
        "type": "function",
        "function": {
            "name": "multiples",
            "description": "Generates a list of all the multiples of a number that are less than a given limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "number": {
                        "type": "integer",
                        "description": "The number to find multiples of.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "The upper limit for the multiples.",
                    },
                },
                "required": ["number", "limit"],
            },
        },
    }


def tool_call_message(arguments: dict, *, call_id: Optional[str] = None) -> dict:
    """Build an assistant message that calls the ``multiples`` tool."""
    tool_call: dict = {
        "type": "function",
        "function": {"name": "multiples", "arguments": arguments},
    }
    if call_id is not None:
        tool_call = {"id": call_id, **tool_call}
    return {"role": "assistant", "tool_calls": [tool_call]}
