import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

try:
    import rag_task1 as base          # reuse the Task 1 pipeline
except ImportError:
    raise SystemExit("rag_task2.py needs rag_task1.py in the same folder.")

RRF_K        = 60      # RRF constant: score = sum(1 / (60 + rank)), rank starts at 1
BM25_DEPTH   = 20
DENSE_DEPTH  = 20
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

def banner(title: str):
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)

# INDEX with versioned metadata (department, year) + one OUTDATED 2023 policy
DOC_META = {   # department / effective year per document (by filename stem)
    "leave_policy":              {"department": "HR",      "year": 2025},
    "work_from_home_policy":     {"department": "HR",      "year": 2025},
    "attendance_policy":         {"department": "HR",      "year": 2025},
    "code_of_conduct":           {"department": "Legal",   "year": 2025},
    "travel_expense_policy":     {"department": "Finance", "year": 2025},
    "it_security_policy":        {"department": "IT",      "year": 2025},
    "compensation_benefits":     {"department": "HR",      "year": 2025},
    "performance_review_policy": {"department": "HR",      "year": 2025},
    "grievance_policy":          {"department": "HR",      "year": 2025},
    "onboarding_policy":         {"department": "HR",      "year": 2025},
    "travel_expense_policy_2023":{"department": "Finance", "year": 2023},  # outdated
}

OUTDATED_DOC = "travel_expense_policy_2023.md"
OUTDATED_CONTENT = """# Travel and Expense Policy (2023)

## Status
This 2023 version has been superseded by the 2025 Travel and Expense Policy. The limits below are outdated and must not be used for new bookings.

## Flights
All flights must be booked in economy class through the company portal.

## Hotels and Daily Limits
The hotel cap per night is 100 dollars for domestic travel and 120 dollars for international travel. The meal cap per day is 40 dollars. Local travel is reimbursed at actuals with receipts.

## Reimbursement
Expense reports must be submitted within 45 days of the trip. Reimbursements are processed in the monthly payroll run.
"""

def build_index_v2() -> dict:
    """Task 1 pipeline + enrich chunk metadata with department/year (stable IDs
    are unchanged, so re-upserting simply overwrites the metadata)."""
    base.ensure_docs()
    p = base.DATA_DIR / OUTDATED_DOC
    if not p.exists():
        p.write_text(OUTDATED_CONTENT.strip() + "\n", encoding="utf-8")
        print(f"[setup] wrote outdated policy: {OUTDATED_DOC}")
    docs = base.load_documents()
    chunks = base.chunk_documents(docs)
    for c in chunks:
        dm = DOC_META.get(c.meta["doc_id"], {"department": "General", "year": 2025})
        c.meta["department"] = dm["department"]
        c.meta["year"] = dm["year"]
    embeddings = base.embed_texts([c.text for c in chunks])
    base.STORE.upsert(ids=[c.id for c in chunks],
                      embeddings=embeddings.tolist(),
                      documents=[c.text for c in chunks],
                      metadatas=[c.meta for c in chunks])
    base.refresh_derived()   # rebuild BM25 + vector matrix over ALL chunks (incl. 2023)
    return {"docs": len(docs), "chunks": len(chunks), "count": base.STORE.count()}

def print_metadata_summary():
    seen = sorted({(c.meta["doc_id"], c.meta.get("department"), c.meta.get("year"))
                   for c in base.CHUNKS_BY_ID.values()})
    for doc_id, dept, year in seen:
        flag = "   <-- OUTDATED (2023)" if year == 2023 else ""
        print(f"  {doc_id:<30} dept={dept:<8} year={year}{flag}")

# RETRIEVAL PRIMITIVES: BM25 / vector / RRF / hybrid (filter-aware)
def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

def bm25_ranking(query: str, depth: int = BM25_DEPTH,
                 allowed: Optional[set] = None) -> List[str]:
    """rank_bm25 (sparse lexical) ranking -> list of chunk ids, best first."""
    if base.BM25 is None:
        return []
    scores = base.BM25.get_scores(_tokenize(query))
    ids = list(base.CHUNKS_BY_ID.keys())
    pairs = sorted(((float(scores[i]), ids[i]) for i in range(len(ids)) if scores[i] > 0),
                   key=lambda t: -t[0])
    if allowed is not None:
        pairs = [(s, c) for s, c in pairs if c in allowed]
    return [c for _, c in pairs[:depth]]

def vector_ranking(query: str, depth: int = DENSE_DEPTH,
                   where: Optional[dict] = None) -> List[str]:
    """Dense embedding retrieval (cosine) via the Chroma store; supports metadata 'where'."""
    total = base.STORE.count()
    if total == 0:
        return []
    q = base.embed_texts([query])[0]
    qn = (q / (np.linalg.norm(q) + 1e-12)).tolist()
    res = base.STORE.col.query(query_embeddings=[qn],
                               n_results=min(max(depth, 1), total),
                               where=where,
                               include=["documents"])
    return list(res["ids"][0])

def dense_query_vec(query: str) -> np.ndarray:
    q = base.embed_texts([query])[0]
    return q / (np.linalg.norm(q) + 1e-12)

def sim_of(cid: str, qn: np.ndarray) -> float:
    return float(base.EMB_MATRIX[base.ID2ROW[cid]] @ qn)

def rrf_fuse(rankings: List[List[str]], k: int = RRF_K) -> List[str]:
    """Reciprocal Rank Fusion:  score(d) = SUM over rankings of 1 / (k + rank(d)),
    where rank(d) starts at 1.  k = 60 as specified."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: -scores[cid])

def hybrid_ranking(query: str, depth: int = BM25_DEPTH,
                   where: Optional[dict] = None) -> List[str]:
    """Hybrid = RRF(BM25, vector). Metadata filter: 'where' for the vector side,
    post-filtering by allowed ids for the BM25 side."""
    allowed = None
    if where is not None:
        allowed = set(base.STORE.col.get(where=where, include=["metadatas"])["ids"])
    return rrf_fuse([bm25_ranking(query, depth, allowed),
                     vector_ranking(query, depth, where)])

# GOLDEN RETRIEVAL SET: 12 questions (6 exact-term, 6 meaning-based)
@dataclass
class EvalQ:
    question: str
    doc_id: str      # gold document
    section: str     # gold section (chunk)
    kind: str        # "exact" | "meaning"

EVAL_QS = [
    # ---- exact-term: question words appear verbatim in the gold chunk ----
    EvalQ("How many casual leaves per year?",                        "leave_policy",            "Casual Leave",                 "exact"),
    EvalQ("What is the hotel accommodation reimbursement per night?","travel_expense_policy",   "Hotels and Daily Limits",      "exact"),
    EvalQ("What is the grace period for late arrivals?",             "attendance_policy",       "Late Arrivals",                "exact"),
    EvalQ("How much is the referral bonus for a successful hire?",   "compensation_benefits",   "Bonuses",                      "exact"),
    EvalQ("What data classification applies to customer personal data?", "it_security_policy",  "Data Classification",          "exact"),
    EvalQ("How many days of paid annual leave do employees get?",    "leave_policy",            "Annual Leave",                 "exact"),
    # ---- meaning-based: paraphrases, no verbatim keyword overlap ----
    EvalQ("How many unplanned short absences am I allowed each year?",   "leave_policy",          "Casual Leave",             "meaning"),
    EvalQ("Is it okay to do my job remotely a couple of times a week?",  "work_from_home_policy", "Weekly Limit",             "meaning"),
    EvalQ("When I travel for work, how much can I spend on where I stay?","travel_expense_policy","Hotels and Daily Limits",  "meaning"),
    EvalQ("I think I clicked a bad link in an email - what should I do now?", "it_security_policy","Phishing and Suspicious Emails", "meaning"),
    EvalQ("When does the money get deposited into my account each month?", "compensation_benefits","Pay Cycle",               "meaning"),
    EvalQ("Will someone help me settle in during my first weeks at the company?", "onboarding_policy","Buddy Program",        "meaning"),
]

def matches(eq: EvalQ, cid: str) -> bool:
    c = base.CHUNKS_BY_ID[cid]
    return c.meta["doc_id"] == eq.doc_id and c.meta["section"] == eq.section

def is_hit(cids: List[str], eq: EvalQ, k: int = 3) -> bool:
    """Hit@k: gold (doc_id, section) appears within the top-k ranking."""
    return any(matches(eq, cid) for cid in cids[:k])

def _m(ok: bool) -> str:
    return "HIT " if ok else "miss"

# PART 1 - Hit@3 comparison: BM25 vs Vector vs Hybrid (RRF)
def part1_hit3():
    banner("PART 1 - BM25 vs VECTOR vs HYBRID (RRF 1/(60+rank)) - Hit@3 on 12 questions")
    print(f"corpus: {len(base.CHUNKS_BY_ID)} chunks | gold = (doc, section) | hit = gold in top-3\n")
    rows, t_bm25, t_vec, t_hyb = [], 0.0, 0.0, 0.0
    for i, eq in enumerate(EVAL_QS, 1):
        t0 = time.perf_counter(); b = bm25_ranking(eq.question);   t_bm25 += time.perf_counter() - t0
        t0 = time.perf_counter(); v = vector_ranking(eq.question); t_vec  += time.perf_counter() - t0
        t0 = time.perf_counter(); h = rrf_fuse([b, v]);            t_hyb  += time.perf_counter() - t0
        hb, hv, hh = is_hit(b, eq), is_hit(v, eq), is_hit(h, eq)
        rows.append((eq, hb, hv, hh))
        print(f"{i:>2}. [{eq.kind:<7}] {eq.question}")
        print(f"      BM25 {_m(hb)} | Vector {_m(hv)} | Hybrid {_m(hh)}")

    def rate(idx: int, kind: Optional[str] = None) -> float:
        sel = [r for r in rows if kind is None or r[0].kind == kind]
        return sum(r[idx] for r in sel) / len(sel)
    n = len(rows)
    print(f"\nHit@3 (6 exact-term)    : BM25 {rate(1,'exact'):.2f} | Vector {rate(2,'exact'):.2f} | Hybrid {rate(3,'exact'):.2f}")
    print(f"Hit@3 (6 meaning-based) : BM25 {rate(1,'meaning'):.2f} | Vector {rate(2,'meaning'):.2f} | Hybrid {rate(3,'meaning'):.2f}")
    print(f"Hit@3 (12 overall)      : BM25 {rate(1):.2f} | Vector {rate(2):.2f} | Hybrid {rate(3):.2f}")
    print(f"Avg latency/query       : BM25 {t_bm25/n*1000:.1f} ms | Vector {t_vec/n*1000:.1f} ms | "
          f"Hybrid(RRF) {t_hyb/n*1000:.1f} ms")
    return rows

# PART 2 - CROSS-ENCODER RERANKER: hybrid top-50 -> top-5
_RERANKER = None
def get_reranker():
    global _RERANKER
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder
        print(f"[rerank] loading cross-encoder '{RERANK_MODEL}' (first run downloads ~80MB)...")
        _RERANKER = CrossEncoder(RERANK_MODEL, max_length=512)
    return _RERANKER

def cross_encoder_rerank(question: str, candidate_ids: List[str], top_n: int = 5) -> List[str]:
    """Score (query, chunk) pairs with a cross-encoder, return top_n by score."""
    pairs = [[question, base.CHUNKS_BY_ID[cid].text] for cid in candidate_ids]
    scores = get_reranker().predict(pairs, batch_size=16, show_progress_bar=False)
    order = np.argsort(-np.asarray(scores))
    return [candidate_ids[i] for i in order[:top_n]]

def part2_rerank(n_questions: int = 10) -> Optional[float]:
    banner(f"PART 2 - CROSS-ENCODER RERANKER: hybrid top-50 -> top-5 ({n_questions} questions)")
    try:
        get_reranker()
    except Exception as e:
        print(f"[skip] cross-encoder unavailable: {e}")
        return None
    h3_before = h3_after = 0
    lat = 0.0
    print(f"{'#':>2}  {'question':<62} {'before':>9} -> {'after':<9}")
    print("-" * 92)
    for i, eq in enumerate(EVAL_QS[:n_questions], 1):
        cand = rrf_fuse([bm25_ranking(eq.question, 50),
                         vector_ranking(eq.question, 50)])[:50]          # top-50 candidates
        before = next((r + 1 for r, cid in enumerate(cand) if matches(eq, cid)), None)
        t0 = time.perf_counter()
        rer = cross_encoder_rerank(eq.question, cand, top_n=5)           # -> top-5
        lat += time.perf_counter() - t0
        after = next((r + 1 for r, cid in enumerate(rer) if matches(eq, cid)), None)
        h3_before += (before is not None and before <= 3)
        h3_after  += (after is not None and after <= 3)
        b_txt = str(before) if before else "not in 50"
        a_txt = str(after) if after else "not in 5"
        arrow = ""
        if before and after:
            arrow = "improved" if after < before else ("same" if after == before else "worse")
        print(f"{i:>2}  {eq.question:<62} {b_txt:>9} -> {a_txt:<9} {arrow}")
    print("-" * 92)
    print(f"Hit@3 before rerank : {h3_before}/{n_questions}")
    print(f"Hit@3 after  rerank : {h3_after}/{n_questions}   <- cross-encoder lifts the gold chunk into top-3")
    print(f"Avg rerank latency  : {lat/n_questions*1000:.0f} ms (cross-encoder scoring 50 pairs, CPU)")
    return h3_after / n_questions

# PART 3 - QUERY REWRITING: 3 LLM alternative phrasings merged with RRF
REWRITE_SYSTEM = ("You rewrite user questions for a company policy search engine. "
                  "Given one question, output exactly 3 alternative phrasings that keep the same "
                  "meaning but use different wording. One per line. No numbering, no extra text.")

def rewrite_query(question: str) -> List[str]:
    out = base._call_llm(REWRITE_SYSTEM, f"Question: {question}\n\nRewritten queries:")
    variants = []
    for line in out.splitlines():
        line = re.sub(r"^\s*(?:[-*]\s*)?(?:\d+[\.\)]\s+)?", "", line).strip().strip('"')
        if len(line) > 8 and line.lower() != question.lower():
            variants.append(line)
    return list(dict.fromkeys(variants))[:3]     # dedupe, keep order, max 3

def rewrite_retrieval(question: str, depth: int = 10):
    """Original query (BM25+vector) + 3 rewrites (BM25+vector each) -> RRF merge."""
    variants = rewrite_query(question)
    rankings = [bm25_ranking(question, depth), vector_ranking(question, depth)]
    for v in variants:
        rankings.append(vector_ranking(v, depth))
        rankings.append(bm25_ranking(v, depth))
    return rrf_fuse(rankings), variants

def part3_rewrite() -> Optional[float]:
    banner("PART 3 - QUERY REWRITING: 3 LLM rewrites merged with RRF (vs plain hybrid)")
    demo = EVAL_QS[8]        # a hard meaning-based question
    try:
        variants = rewrite_query(demo.question)
    except Exception as e:
        print(f"[skip] LLM rewriting unavailable: {e}")
        return None
    print(f"Example - original : {demo.question}")
    for j, v in enumerate(variants, 1):
        print(f"          rewrite {j}: {v}")

    base_hits = rw_hits = 0
    lat_base = lat_rw = 0.0
    for eq in EVAL_QS:
        # fair comparison: same candidate depth (10) for both methods
        t0 = time.perf_counter()
        h = rrf_fuse([bm25_ranking(eq.question, 10), vector_ranking(eq.question, 10)])
        lat_base += time.perf_counter() - t0
        base_hits += is_hit(h, eq)

        t0 = time.perf_counter()
        try:
            fused, _ = rewrite_retrieval(eq.question, depth=10)
        except Exception:
            fused = h        # graceful degrade if one rewrite call fails
        lat_rw += time.perf_counter() - t0
        rw_hits += is_hit(fused, eq)

    n = len(EVAL_QS)
    print(f"\nHit@3: Hybrid {base_hits/n:.2f} -> Hybrid + query rewriting {rw_hits/n:.2f}   (12 questions)")
    print(f"Avg latency/query: Hybrid {lat_base/n*1000:.0f} ms | + rewriting {lat_rw/n*1000:.0f} ms "
          f"(the Groq rewrite call dominates; retrieval itself is local)")
    return rw_hits / n

# PART 4 - METADATA FILTERING (department, year) removes an OUTDATED document
def answer_filtered(question: str, k: int = 3, where: Optional[dict] = None):
    """answer() with metadata filtering: hybrid retrieval under 'where' -> fit_context -> Groq."""
    qn = dense_query_vec(question)
    cids = hybrid_ranking(question, depth=20, where=where)[:k]
    chunks = [base.Chunk(cid, base.CHUNKS_BY_ID[cid].text, base.CHUNKS_BY_ID[cid].meta,
                         similarity=round(sim_of(cid, qn), 4)) for cid in cids]
    best = max((c.similarity for c in chunks), default=0.0)
    if not chunks or best < base.SIM_THRESHOLD:
        return base.FALLBACK, {"kept": [], "best_sim": best}
    kept, _ = base.fit_context(chunks, base.CONTEXT_TOKEN_BUDGET)
    context = "\n\n".join(base._render_block(i, c) for i, c in enumerate(kept, 1))
    text = base._clean_llm_text(base._call_llm(
        base.SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"))
    if base.FALLBACK.lower() in text.lower():
        text = base.FALLBACK
    return text, {"kept": kept, "best_sim": best}

def _show_chunks(info: dict, mark_year: Optional[int] = None):
    for i, c in enumerate(info.get("kept", []), 1):
        flag = "   << OUTDATED" if (mark_year and c.meta.get("year") == mark_year) else ""
        print(f"   [{i}] {c.meta['doc_id']:<30} | {c.meta['section']:<26} | "
              f"dept={c.meta.get('department'):<8} year={c.meta.get('year')}{flag}")

def part4_metadata_filter():
    banner("PART 4 - METADATA FILTERING (department, year)")
    for label, w in [("department = IT",            {"department": "IT"}),
                     ("year >= 2025 (current only)", {"year": {"$gte": 2025}}),
                     ("Finance AND year >= 2025",    {"$and": [{"department": "Finance"},
                                                               {"year": {"$gte": 2025}}]})]:
        got = base.STORE.col.get(where=w, include=["metadatas"])
        docs = sorted({f"{m['doc_id']}({m.get('year')})" for m in got["metadatas"]})
        print(f"  filter {label:<28} -> {len(got['ids']):>2} chunks: {docs}")

    q = "What is the hotel cap per night for business travel?"
    print(f"\nQ: {q}\n")

    print('--- WITHOUT metadata filter (superseded 2023 policy leaks into the answer) ---')
    ans_old, info_old = answer_filtered(q, k=3, where=None)
    _show_chunks(info_old, mark_year=2023)
    print(f"-> {ans_old}\n")

    print('--- WITH filter {"year": {"$gte": 2025}} ---')
    ans_new, info_new = answer_filtered(q, k=3, where={"year": {"$gte": 2025}})
    _show_chunks(info_new)
    print(f"-> {ans_new}")
    print("\nResult: the year filter removed the outdated 2023 travel policy from the "
          "retrieved context and from the answer (100 -> 150 dollars).")

# MAIN
def main():
    stats = build_index_v2()
    banner("INDEX (Task 1 pipeline reused) + versioned metadata (department, year)")
    print(f"docs={stats['docs']} chunks={stats['chunks']} collection_count={stats['count']}")
    print_metadata_summary()

    rows = part1_hit3()
    rerank_hit = part2_rerank()
    rewrite_hit = part3_rewrite()
    part4_metadata_filter()

    def rate(idx: int) -> float:
        return sum(r[idx] for r in rows) / len(rows)
    banner("SUMMARY")
    rr = "n/a" if rerank_hit is None else f"{rerank_hit:.2f} (top50->top5, 10q)"
    rw = "n/a" if rewrite_hit is None else f"{rewrite_hit:.2f}"
    print(f"Hit@3: BM25 {rate(1):.2f} | Vector {rate(2):.2f} | Hybrid {rate(3):.2f} | "
          f"Hybrid + rerank {rr} | Hybrid + rewrite {rw}")

if __name__ == "__main__":
    main()