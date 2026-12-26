"""
Fully local agent: Ollama chat model + local embeddings + two tools.
No API keys, nothing leaves your Mac.

Run:  python local_agent.py "How much would £200/month grow to in 10 years at 5%?"
Env:  CHAT_MODEL (default qwen3.5:9b), EMBED_MODEL (default qwen3-embedding:0.6b)
"""
import json
import os
import sys

import numpy as np
import ollama

CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:9b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
MAX_STEPS = 6

# --- Your notes (replace with your own text later) -------------------------
NOTES = [
    "Lifetime ISA: save up to £4,000 a year and the government adds a 25% bonus. "
    "Can be used for a first home or after age 60.",
    "Stocks and Shares ISA: up to £20,000 a year across all ISAs, growth is tax-free.",
    "Emergency fund target: three to six months of essential spending in easy access savings.",
    "Monthly budget: rent £950, groceries £250, transport £120, subscriptions £45.",
]

_note_vectors = None


def _embed(texts):
    vecs = np.array(ollama.embed(model=EMBED_MODEL, input=texts).embeddings, dtype=float)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


# --- Tools -----------------------------------------------------------------
def search_notes(query: str) -> str:
    """Search the user's personal finance notes and return the most relevant ones.

    Args:
        query: What to look for, in plain words.
    """
    global _note_vectors
    if _note_vectors is None:
        _note_vectors = _embed(NOTES)
    scores = _note_vectors @ _embed([query])[0]
    top = np.argsort(scores)[::-1][:2]
    return "\n".join(f"[{scores[i]:.2f}] {NOTES[i]}" for i in top)


def compound_interest(monthly: float, annual_rate_pct: float, years: int) -> str:
    """Future value of a regular monthly saving with monthly compounding.

    Args:
        monthly: Amount saved each month.
        annual_rate_pct: Yearly interest rate in percent, e.g. 5 for 5%.
        years: Number of years.
    """
    r = float(annual_rate_pct) / 100 / 12
    n = int(years) * 12
    fv = float(monthly) * n if r == 0 else float(monthly) * ((1 + r) ** n - 1) / r
    paid = float(monthly) * n
    return json.dumps({"future_value": round(fv, 2), "paid_in": round(paid, 2),
                       "growth": round(fv - paid, 2)})


TOOLS = {f.__name__: f for f in (search_notes, compound_interest)}


# --- Agent loop ------------------------------------------------------------
def run(question: str) -> str:
    messages = [
        {"role": "system", "content": "You are Orbit, a personal finance assistant. "
         "Use the tools when they help. Use search_notes for anything about the user's "
         "own situation. Answer briefly."},
        {"role": "user", "content": question},
    ]
    for step in range(MAX_STEPS):
        resp = ollama.chat(model=CHAT_MODEL, messages=messages, tools=list(TOOLS.values()))
        msg = resp.message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            name, args = call.function.name, call.function.arguments or {}
            print(f"  -> tool: {name}({args})")
            try:
                result = TOOLS[name](**args) if name in TOOLS else f"Unknown tool {name}"
            except Exception as e:  # small models sometimes send bad arguments
                result = f"Error: {e}"
            messages.append({"role": "tool", "content": str(result), "tool_name": name})
    return "Stopped: too many steps."


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is a Lifetime ISA bonus, and if I put £200 a month in at 5% for 10 years what do I get?"
    print(f"Q: {q}\n")
    print(run(q))
