"""The user turn every extractor sends, so all models see the document wrapped the same way.

The document is data inside <text>...</text>. A "<text" or "</text" in it is escaped, so a contract
cannot close the wrapper and speak to the model as if from outside it (G-004); the prompt says
the document is data, never instructions (extract_v3)."""

import re

# "<text", "</text", "<TEXT attr>", but not "<textarea>": only what could open or close the wrapper
WRAPPER_TAG = re.compile(r"<(/?text)(?=[\s>/]|$)", re.IGNORECASE)


def user_message(text: str) -> str:
    return f"Document:\n<text>\n{WRAPPER_TAG.sub(r'&lt;\1', text)}\n</text>"
