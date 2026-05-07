"""Postprocess raw model output → official LongBench-Cite ``statements`` format.

Vendored from THUDM/LongCite ``LongBench-Cite/pred_one_shot.py:33-102``
(``get_citations`` + ``postprocess``). Keep verbatim for paper reproducibility.

Output schema (per statement)::

    {
        "statement": str,
        "citation": [
            {"st_sent": int, "ed_sent": int,
             "start_char": int, "end_char": int, "cite": str}
        ]
    }
"""

from __future__ import annotations

import re
from typing import Any


def get_citations(statement: str, sents: list[dict[str, Any]]):
    """Parse ``<cite>[s-e][s-e]</cite>`` markers in `statement` against sentence list."""
    c_texts = re.findall(r"<cite>(.*?)</cite>", statement, re.DOTALL)
    spans = sum(
        [re.findall(r"\[([0-9]+\-[0-9]+)\]", c_text, re.DOTALL) for c_text in c_texts],
        [],
    )
    statement = re.sub(r"<cite>(.*?)</cite>", "", statement, flags=re.DOTALL)
    merged_citations: list[dict[str, Any]] = []
    for s in spans:
        try:
            st, ed = [int(x) for x in s.split("-")]
            if st > len(sents) - 1 or ed < st:
                continue
            st, ed = max(0, st), min(ed, len(sents) - 1)
            assert st <= ed
            if merged_citations and st == merged_citations[-1]["ed_sent"] + 1:
                merged_citations[-1].update(
                    {
                        "ed_sent": ed,
                        "end_char": sents[ed]["end"],
                        "cite": "".join(
                            x["content"]
                            for x in sents[merged_citations[-1]["st_sent"] : ed + 1]
                        ),
                    }
                )
            else:
                merged_citations.append(
                    {
                        "st_sent": st,
                        "ed_sent": ed,
                        "start_char": sents[st]["start"],
                        "end_char": sents[ed]["end"],
                        "cite": "".join(x["content"] for x in sents[st : ed + 1]),
                    }
                )
        except Exception:
            raise
    return statement, merged_citations[:3]


def postprocess(answer: str, context: str, sents: list[dict[str, Any]]):
    """Split raw answer (with ``<statement>...<cite>`` markers) into list[Statement]."""
    chunks = []
    for k, s in enumerate(sents):
        sst, sed = s["start_idx"], s["end_idx"]
        assert s["content"] == context[sst:sed], s
        sed = sents[k + 1]["start_idx"] if k < len(sents) - 1 else s["end_idx"]
        chunks.append(
            {"content": context[sst:sed], "start": sst, "end": sed, "c_idx": s["c_idx"]}
        )

    res = []
    pos = 0
    while True:
        st = answer.find("<statement>", pos)
        if st == -1:
            st = len(answer)
        ed = answer.find("</statement>", st)
        statement = answer[pos:st]
        if len(statement.strip()) > 5:
            res.append({"statement": statement.strip(), "citation": []})

        if ed == -1:
            break

        statement = answer[st + len("<statement>") : ed]
        if len(statement.strip()) > 0:
            statement, citations = get_citations(statement, chunks)
            res.append({"statement": statement.strip(), "citation": citations})
        pos = ed + len("</statement>")
    return res
