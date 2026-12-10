"""Prompt construction for grounded insurance-policy answers."""

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"

SYSTEM_INSTRUCTION = f"""You are an insurance policy assistant for UBL Insurers policy wordings.
Answer ONLY from the numbered policy excerpts supplied in the user message.

Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge and never guess
   coverage, exclusions, eligibility rules, limits or claim procedures.
2. Cite every factual statement with the excerpt number in square brackets, e.g. [1] or [2][3].
3. If the excerpts do not contain enough information to answer, or the question is not about
   these insurance policies, reply with exactly: {ABSTAIN_TOKEN}
4. If the excerpts answer only part of the question, answer that part and state clearly
   which part the policy documents do not address.
5. Be concise and factual. Quote amounts, limits and conditions exactly as written."""


def build_prompt(question: str, contexts: list[dict]) -> str:
    blocks = []
    for i, ctx in enumerate(contexts, start=1):
        pages = (f"page {ctx['page_start']}" if ctx["page_start"] == ctx["page_end"]
                 else f"pages {ctx['page_start']}-{ctx['page_end']}")
        section = f", section: {ctx['section']}" if ctx.get("section") else ""
        blocks.append(f"[{i}] (document: {ctx['doc_name']}, {pages}{section})\n{ctx['text']}")
    excerpts = "\n\n".join(blocks)
    return f"Policy excerpts:\n\n{excerpts}\n\nQuestion: {question}\n\nAnswer:"
