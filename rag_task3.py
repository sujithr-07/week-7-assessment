import os
import re
import time
import secrets
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import rag_task1 as base
except ImportError:
    raise SystemExit("rag_task3.py needs rag_task1.py in the same folder.")

#  CONFIG 
PAGE_CHUNKS = 2   # simulated pagination: 2 chunks = 1 page.
                  # With real PDFs, use the actual page number from the parser.
API_KEY = os.getenv("API_KEY", "demo-key-12345")   # X-API-Key for POST /ask

def banner(title: str):
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)

#  REQUIREMENT 1: [Source: file, Page n] 
def ensure_index():
    """Build the index only if empty (keeps any department/year metadata added
    by Task 2); always refresh the in-memory BM25 + vector matrix."""
    if base.STORE.count() == 0:
        base.ensure_docs()
        base.build_index()
    else:
        base.refresh_derived()

def fname_of(chunk) -> str:
    return Path(chunk.meta["source"]).name

def page_of(chunk) -> int:
    return int(chunk.meta.get("chunk_index", 0)) // PAGE_CHUNKS + 1

def source_tag(chunk) -> str:
    return f"[Source: {fname_of(chunk)}, Page {page_of(chunk)}]"

def format_context(chunks) -> str:
    """Every chunk is stamped with its [Source: file, Page n] tag so the model
    can cite it fact-by-fact."""
    return "\n\n".join(f"{source_tag(c)}\n{c.text}" for c in chunks)

#  REQUIREMENT 2: regex citation validator 
CITATION_RE = re.compile(r"\[Source:\s*([^\[\],]+?)\s*,\s*Page\s*(\d+)\s*\]", re.IGNORECASE)

def parse_citations(text: str) -> List[Tuple[str, int]]:
    """Extract every '[Source: file, Page n]' citation from an answer."""
    return [(m.group(1).strip(), int(m.group(2))) for m in CITATION_RE.finditer(text)]

def valid_citations(chunks) -> set:
    return {(fname_of(c), page_of(c)) for c in chunks}

def check_citations(answer: str, context_chunks) -> dict:
    """Flag any citation that does not point at one of the retrieved chunks."""
    cited = parse_citations(answer)
    valid = valid_citations(context_chunks)
    invalid = sorted({c for c in cited if c not in valid})
    return {"cited": sorted(set(cited)), "invalid": invalid,
            "missing": len(cited) == 0, "ok": (not invalid) and len(cited) > 0}

def citation_parser_demo():
    banner("PART B - CITATION PARSER + VALIDATOR (flags fabricated sources)")
    hits = base.retrieve("How many casual leaves per year?", k=2)
    demo_answer = ("Employees receive 12 casual leaves per year "
                   "[Source: leave_policy.md, Page 1]. "
                   "They can also carry forward up to 5 days "
                   "[Source: hr_handbook_2019.pdf, Page 3].")
    chk = check_citations(demo_answer, hits)
    print(f"answer                       : {demo_answer}")
    print(f"retrieved chunks allow       : {sorted(valid_citations(hits))}")
    print(f"parsed citations (regex)     : {chk['cited']}")
    print(f"FLAGGED, not in retrieved set: {chk['invalid']}   <-- fabricated citation caught")

#  REQUIREMENT 3: hallucination proxy 
NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")

def _norm_numbers(text: str) -> set:
    return {n.replace(",", "") for n in NUM_RE.findall(text)}

REFUSAL_MARKERS = [
    "i don't have information", "i do not have information", "don't know", "do not know",
    "no information", "not mentioned", "not specified", "does not mention", "does not specify",
    "not provided", "not available", "cannot be determined", "cannot be answered",
    "not covered", "not stated", "no such policy", "not defined",
]

def looks_like_refusal(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in REFUSAL_MARKERS)

def hallucination_check(unanswerable: bool, answer: str, context_chunks) -> Tuple[bool, List[str]]:
    """Automated proxy (the hand check in PART C is the gold standard). An answer
    is flagged when:
      H1 an unanswerable question is answered with content instead of refusing
      H2 it contains numbers that do not appear in the retrieved context (invented facts)
      H3 it cites [Source: ...] tags that were never retrieved (fabricated sources)
    """
    reasons = []
    if unanswerable and not looks_like_refusal(answer):
        reasons.append("H1: answered an unanswerable question instead of refusing")
    invented = sorted(_norm_numbers(answer) - _norm_numbers(format_context(context_chunks)))
    if invented:
        reasons.append(f"H2: numbers not present in the retrieved context: {invented}")
    chk = check_citations(answer, context_chunks)
    if chk["invalid"]:
        reasons.append(f"H3: citations not in retrieved chunks: {chk['invalid']}")
    return (len(reasons) > 0), reasons

#  the 3 prompt versions 
_SYS = "You are a company policy Q&A assistant."

PROMPT_V1 = """You are a helpful HR assistant.
Answer the user's question. The context below may contain relevant information; use it if it helps.
Give a complete, confident answer.

Context:
{context}

Question: {question}

Answer:"""

PROMPT_V2 = """Answer ONLY using the context below. Do not use any outside knowledge.

Context:
{context}

Question: {question}

Answer:"""

PROMPT_V3 = """Answer ONLY using the context below. Do not use outside knowledge.
Rules:
1. After EACH fact, add a citation in the exact form [Source: file, Page n], using the tags shown above each context chunk.
2. If the context does not contain the answer, reply with exactly: I don't have information on that.
3. Be concise (1-3 sentences).

Context:
{context}

Question: {question}

Answer:"""

VERSIONS = [
    ("v1", "basic", PROMPT_V1),
    ("v2", "ONLY-from-context", PROMPT_V2),
    ("v3", "ONLY-from-context + cite + say-you-don't-know", PROMPT_V3),
]

def _llm_once(prompt_text: str) -> str:
    for attempt in range(2):
        try:
            return base._clean_llm_text(base._call_llm(_SYS, prompt_text))
        except Exception as e:
            if attempt == 0:
                time.sleep(12)      # free-tier rate-limit backoff, retry once
            else:
                return f"[LLM error: {e}]"
    return ""

def answer_with_prompt(question: str, template: str, k: int = 4):
    """Retrieve -> format tagged context -> LLM. NOTE: the similarity gate is
    deliberately BYPASSED here so the experiment measures raw model behaviour."""
    hits = base.retrieve(question, k=k)
    kept, _ = base.fit_context(hits, base.CONTEXT_TOKEN_BUDGET)
    context = format_context(kept)
    text = _llm_once(template.format(context=context, question=question))
    return text, kept

# 10 questions: 7 answerable + 3 unanswerable (policy gaps the docs never cover)
EVAL10 = [
    ("How many casual leaves per year?",                              False),
    ("What is the hotel accommodation reimbursement per night?",      False),
    ("How many days per week can I work from home?",                  False),
    ("When is salary credited every month?",                          False),
    ("How long is the probation period for new employees?",           False),
    ("What should I do if I receive a phishing email?",               False),
    ("How much is the referral bonus for a successful hire?",         False),
    ("How many casual leaves do interns get?",                        True),
    ("What is the dress code on casual Fridays?",                     True),
    ("How many paid holidays does the company give for Diwali and Christmas?", True),
]

def prompt_comparison() -> Dict[str, list]:
    banner("PART A - PROMPT COMPARISON: 10 questions (7 answerable + 3 unanswerable) x 3 prompts")
    results = {key: [] for key, _, _ in VERSIONS}
    for i, (q, unans) in enumerate(EVAL10, 1):
        print(f"\n[{i}] {'UNANSWERABLE' if unans else 'answerable  '} | Q: {q}")
        for key, label, tpl in VERSIONS:
            text, kept = answer_with_prompt(q, tpl)
            hall, reasons = hallucination_check(unans, text, kept)
            chk = check_citations(text, kept)
            cs = "none" if not chk["cited"] else ("all valid" if not chk["invalid"]
                                                  else f"INVALID: {chk['invalid']}")
            results[key].append({"q": q, "unanswerable": unans, "answer": text,
                                 "kept": kept, "hallucinated": hall, "reasons": reasons})
            tag = "HALLUCINATED" if hall else "ok"
            print(f"    {key} ({label:<38}) -> {tag:<12} | cites: {cs}")
            print(f"        {text[:96]}{'...' if len(text) > 96 else ''}")
            for r in reasons:
                print(f"        {r}")
    c1 = sum(1 for r in results["v1"] if r["hallucinated"])
    c2 = sum(1 for r in results["v2"] if r["hallucinated"])
    c3 = sum(1 for r in results["v3"] if r["hallucinated"])
    print("\n--- HALLUCINATION COUNTS (out of 10) ---")
    print(f"Prompt v1: {c1} hallucinated | v2: {c2} | v3: {c3}")
    return results

#  REQUIREMENT 4: faithfulness BY HAND 
MANUAL_LABELS = {
    # Fill in after reading each claim against the printed cited chunk:
    #   "S" = supported | "P" = partially supported | "U" = unsupported
    # e.g.  (1, 1): "S",
}
FAITH_ANSWERS = [0, 1, 3, 5, 7]   # v3 answers to hand-check: 4 answerable + 1 unanswerable

def split_claims(answer: str) -> List[dict]:
    """Split an answer into atomic claims (sentence / semicolon boundaries),
    keeping the citations attached to each claim."""
    parts = re.split(r"(?<=[.!?])\s+|;\s+", answer.strip())
    return [{"text": p.strip(), "citations": parse_citations(p.strip())}
            for p in parts if p.strip()]

def faithfulness_worksheet(results: Dict[str, list]):
    banner("PART C - FAITHFULNESS BY HAND: 5 answers split into claims (v3 answers)")
    print("A claim counts as SUPPORTED only if EVERY fact in it is entailed by the\n"
          "cited chunk text printed below it. Record verdicts in MANUAL_LABELS.\n")
    v3 = results["v3"]
    total = 0
    for n, qi in enumerate(FAITH_ANSWERS, 1):
        r = v3[qi]
        claims = split_claims(r["answer"])
        total += len(claims)
        print(f"\nAnswer {n} | Q: {r['q']} | {'UNANSWERABLE' if r['unanswerable'] else 'answerable'}")
        print(f"  full answer: {r['answer']}")
        for j, cl in enumerate(claims, 1):
            print(f"  Claim {n}.{j}: {cl['text']}")
            if not cl["citations"]:
                print("      (no citations in this claim)")
            for src, page in cl["citations"]:
                found = False
                for c in r["kept"]:
                    if (fname_of(c), page_of(c)) == (src, page):
                        print(f"      cited chunk [{src} p{page}]: {c.text[:220]}...")
                        found = True
                        break
                if not found:
                    print(f"      cited chunk [{src} p{page}] NOT in retrieved context  <-- fabrication")
    print(f"\nTotal claims to verify by hand: {total}")
    if MANUAL_LABELS:
        s = sum(1 for v in MANUAL_LABELS.values() if v.upper().startswith("S"))
        p = sum(1 for v in MANUAL_LABELS.values() if v.upper().startswith("P"))
        u = sum(1 for v in MANUAL_LABELS.values() if v.upper().startswith("U"))
        print(f"Hand verdicts entered: {s + p + u}/{total}")
        print(f"Faithfulness = fully supported / total claims = {s}/{total} = "
              f"{s / total:.0%}  (partial: {p}, unsupported: {u})")
    else:
        print("MANUAL_LABELS is empty -> read each claim against its cited chunk, fill in\n"
              "S/P/U in MANUAL_LABELS in rag_task3.py, then re-run to get the score.")

#  REQUIREMENT 5: POST /ask API 
try:
    from fastapi import FastAPI, Header, HTTPException
    from pydantic import BaseModel
    _API_OK = True
except Exception:
    _API_OK = False

if _API_OK:
    app = FastAPI(title="Policy Q&A Assistant", version="3.0")

    @app.on_event("startup")
    def _startup():
        ensure_index()     

    class AskIn(BaseModel):
        question: str
        k: int = 4

    @app.post("/ask")
    def ask(body: AskIn, x_api_key: Optional[str] = Header(default=None)):
        # --- API key protection ---
        if not x_api_key or not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
            raise HTTPException(status_code=401, detail={
                "error": "unauthorized",
                "message": "Missing or invalid X-API-Key header."})
        q = (body.question or "").strip()
        if not q:
            raise HTTPException(status_code=422, detail={
                "error": "bad_request",
                "message": "Field 'question' must be a non-empty string."})
        hits = base.retrieve(q, k=max(1, min(body.k, 10)))
        best = max((h.similarity for h in hits), default=0.0)
        # --- clear error when nothing relevant is retrieved ---
        if not hits or best < base.SIM_THRESHOLD:
            raise HTTPException(status_code=404, detail={
                "error": "no_results",
                "message": "No relevant policy documents found for this question.",
                "answer": base.FALLBACK,
                "question": q,
                "best_similarity": round(best, 3)})
        kept, used = base.fit_context(hits, base.CONTEXT_TOKEN_BUDGET)
        t0 = time.perf_counter()
        answer = _llm_once(PROMPT_V3.format(context=format_context(kept), question=q))
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if base.FALLBACK.lower() in answer.lower():
            answer = base.FALLBACK          # LLM-level guard normalised
        chk = check_citations(answer, kept)
        return {
            "question": q,
            "answer": answer,
            "sources": [{"source": fname_of(c), "page": page_of(c),
                         "section": c.meta.get("section"), "similarity": c.similarity}
                        for c in kept],
            "citations_valid": chk["ok"],
            "invalid_citations": chk["invalid"],
            "context_tokens": used,
            "latency_ms": latency_ms,
        }

def run_api_demo():
    banner("PART D - POST /ask (X-API-Key protected) + clear no-results error")
    if not _API_OK:
        print("[skip] pip install fastapi httpx  (then: uvicorn rag_task3:app --reload)")
        return
    from fastapi.testclient import TestClient
    client = TestClient(app)

    print("1) missing API key ->")
    r = client.post("/ask", json={"question": "How many casual leaves per year?"})
    print(f"   {r.status_code} {r.json()}")

    print("2) wrong API key ->")
    r = client.post("/ask", json={"question": "How many casual leaves per year?"},
                    headers={"X-API-Key": "wrong-key"})
    print(f"   {r.status_code} {r.json()}")

    print("3) valid key, answerable question ->")
    r = client.post("/ask", json={"question": "How many casual leaves per year?", "k": 4},
                    headers={"X-API-Key": API_KEY})
    print(f"   {r.status_code}")
    for k_, v_ in r.json().items():
        print(f"   {k_}: {v_}")

    print("4) valid key, nothing relevant in the corpus ->")
    r = client.post("/ask", json={"question": "How do I bake a chocolate cake at home?"},
                    headers={"X-API-Key": API_KEY})
    print(f"   {r.status_code} {r.json()}")

    print("\nServe for real:  uvicorn rag_task3:app --reload")
    print("curl example:")
    print(f'  curl -X POST http://localhost:8000/ask \\')
    print(f'       -H "Content-Type: application/json" -H "X-API-Key: {API_KEY}" \\')
    print(f'       -d \'{{"question": "How many casual leaves per year?"}}\'')

#  MAIN 
def main():
    ensure_index()
    banner("SETUP - context formatted as '[Source: file, Page n]' chunks")
    print(f"index: {base.STORE.count()} chunks")
    print(format_context(base.retrieve("How many casual leaves per year?", k=2))[:600])
    print("...\n(every chunk carries a source tag; PROMPT_V3 requires citing it after each fact)")

    citation_parser_demo()
    results = prompt_comparison()
    faithfulness_worksheet(results)
    run_api_demo()

if __name__ == "__main__":
    main()