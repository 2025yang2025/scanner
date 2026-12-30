"""Regression tests for the 2026-12-29 Telegram HTTP 400 failure.

Run: python3 test_telegram_split.py
Extracts split_telegram_message/_balance_html_chunks from scanner.py via
AST so the test needs no pandas/yfinance and never sends anything.
"""
import ast
import re
from pathlib import Path


def load_split(path):
    tree = ast.parse(Path(path).read_text())
    wanted = {"split_telegram_message", "_balance_html_chunks"}
    body = [n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"re": re}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns["split_telegram_message"]


def unbalanced(chunk):
    stack = []
    for m in re.finditer(r"<(/?)(b|i|code|u|s)>", chunk):
        if m.group(1):
            if stack and stack[-1] == m.group(2):
                stack.pop()
            else:
                return f"stray </{m.group(2)}>"
        else:
            stack.append(m.group(2))
    return f"unclosed {stack}" if stack else None


split = load_split(Path(__file__).with_name("scanner.py"))

HEADER = "📈 <b>【策略一】日K MACD &gt; 0 &amp; KD &gt; 20</b>\n"
LABELS = "<code>2330.TW</code>(<i>台積電</i>)[1000.0元], " * 80

# 1. Sweep every padding so the chunk boundary lands at every offset
#    inside the <b> header and inside <i>/<code> labels.
for pad in range(3000, 3600):
    msg = "x" * pad + "\n" + HEADER + "↳ " + LABELS + "\n"
    chunks = split(msg)
    assert len(chunks) >= 2
    for i, chunk in enumerate(chunks):
        assert unbalanced(chunk) is None, (pad, i, unbalanced(chunk), chunk[-80:])
        # closers/reopeners may add a few chars; Telegram limit is 4096
        assert len(chunk) <= 3520, (pad, i, len(chunk))

# 2. Exact shape of the 2026-12-29 failure: boundary inside <b>...</b>.
msg = "x" * 3458 + "\n" + HEADER + "↳ 無\n"
chunks = split(msg)
assert all(unbalanced(c) is None for c in chunks), chunks
assert chunks[0].rstrip().endswith("</b>"), chunks[0][-60:]

# 3. Short report stays one chunk, unchanged apart from trailing newline.
short = "🇹🇼 <b>【報告】</b>\n↳ 今日無符合標的。 💤\n"
chunks = split(short)
assert len(chunks) == 1 and chunks[0].strip() == short.strip()

# 4. Long strategy line split at ", " between labels stays balanced.
msg = HEADER + "↳ " + LABELS + "\n"
chunks = split(msg)
assert all(unbalanced(c) is None for c in chunks)

print("all telegram split tests passed")
