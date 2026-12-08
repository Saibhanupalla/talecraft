"""Pull completed fields out of a structured LLM response while it is still streaming.

The GM writes ``{"lines": [{"speaker": ..., "text": ...}, ...], ...}``. Each ``lines``
item is handed to the voice layer the moment its closing brace arrives, so the first line
is spoken while the model is still writing the rest of the turn.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable


def complete_array_items(buffer: str, key: str) -> list[str]:
    """Raw JSON of every fully closed object in the array at ``key`` (top level only)."""
    match = re.search(rf'"{re.escape(key)}"\s*:\s*\[', buffer)
    if not match:
        return []
    items: list[str] = []
    depth = 0
    start = -1
    in_string = escaped = False
    for i in range(match.end(), len(buffer)):
        ch = buffer[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                items.append(buffer[start : i + 1])
                start = -1
        elif ch == "]" and depth == 0:
            break
    return items


def complete_string_field(buffer: str, key: str) -> str | None:
    """Value of a string field once its closing quote has arrived."""
    match = re.search(rf'"{re.escape(key)}"\s*:\s*"', buffer)
    if not match:
        return None
    escaped = False
    for i in range(match.end(), len(buffer)):
        ch = buffer[i]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            try:
                return json.loads(buffer[match.end() - 1 : i + 1])
            except json.JSONDecodeError:
                return None
    return None


class LineStreamer:
    """Feeds ``on_line(speaker, text)`` once per completed ``lines`` item, in order."""

    def __init__(self, on_line: Callable[[str, str], None], normalize: Callable[[str], str]):
        self.on_line = on_line
        self.normalize = normalize
        self.emitted: list[tuple[str, str]] = []

    def feed(self, buffer: str) -> None:
        items = complete_array_items(buffer, "lines")
        for raw in items[len(self.emitted) :]:
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                item = {}
            speaker = self.normalize(str(item.get("speaker", "")))
            text = str(item.get("text", "")).strip()
            self.emitted.append((speaker, text))
            if text:
                self.on_line(speaker, text)


class ReplyStreamer:
    """Feeds ``on_line(speaker, reply)`` as soon as a cast reply string is complete."""

    def __init__(self, on_line: Callable[[str, str], None], speaker: str):
        self.on_line = on_line
        self.speaker = speaker
        self.emitted: str | None = None

    def feed(self, buffer: str) -> None:
        if self.emitted is not None:
            return
        reply = complete_string_field(buffer, "reply")
        if reply is not None:
            self.emitted = reply.strip()
            if self.emitted:
                self.on_line(self.speaker, self.emitted)
