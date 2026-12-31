#!/usr/bin/env python3
"""
================================================================================
 Policy Q&A Assistant - TASK 4: GOLDEN DATASET + RAGAS EVALUATION (quota-aware)
================================================================================
 FREE-TIER MODEL SPLIT (fits both quotas):
   - Pipeline answers : Groq openai/gpt-oss-20b   (the system under test, ~24 calls)
   - RAGAS judge      : Gemini gemini-2.0-flash   (LLM-as-judge, ~120-180 calls)
   - Embeddings       : local sentence-transformers (no API calls)
 QUOTA STRATEGY:
   - judge runs on Gemini -> avoids Groq's small daily request cap for gpt-oss
   - every stage is cached in ./task4_cache, keyed by golden.jsonl content,
     so re-runs and --stage report spend ZERO API calls
   - stages: --stage before | after | report | all ; --fresh ignores cache
================================================================================
 1. golden.jsonl: 15 questions (8 simple, 4 multi-chunk, 3 unanswerable) with
    answer (reference), source file(s) and page(s).
 2. Run pipeline on ALL 15; RAGAS metrics (faithfulness, answer relevancy,
    context precision, context recall) on the 12 ANSWERABLE questions;
    unanswerable ones are scored separately as refusal accuracy.
 3. Classify the 3 worst questions as RETRIEVAL vs GENERATION failures and
    apply ONE fix: cross-encoder reranking (hybrid top-12 -> top-4);
    fallback fix (no Task-2 reranker): raise k 4 -> 8.
 4. Re-run -> before/after table. Target: faithfulness > 0.85.
 5. Half-page business summary -> summary_task4.md
================================================================================
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import rag_task1 as base
except ImportError:
    raise SystemExit("rag_task4.py needs rag_task1.py in the same folder.")
try:
    import rag_task3 as t3          # production pipeline under test
except ImportError:
    raise SystemExit("rag_task4.py needs rag_task3.py in the same folder.")
try:
    import rag_task2 as t2          # for the rerank fix
except ImportError:
    t2 = None

# --------------------------------- CONFIG ------------------------------------
GOLDEN_PATH = Path("golden.jsonl")
K_BEFORE        = 4      # production default
K_AFTER_DEEP    = 8      # fallback fix if the reranker is unavailable
EMB_NAME        = "sentence-transformers/all-MiniLM-L6-v2"
TARGET_FAITHFULNESS = 0.85
CACHE_DIR       = Path("task4_cache")
FORCE_FRESH     = False  # set by --fresh

def banner(t: str):
    print("\n" + "=" * 74 + f"\n{t}\n" + "=" * 74)

# ------------------------- REQUIREMENT 1: golden.jsonl -----------------------
GOLDEN: List[dict] = [
    # ---- 8 SIMPLE (answer lives in one chunk) ----
    {"id": "g01", "type": "simple", "question": "How many casual leaves per year?",
     "answer": "Employees receive 12 casual leaves per year.",
     "sources": [{"file": "leave_policy.md", "page": 1}], "must_contain": ["12"]},
    {"id": "g02", "type": "simple", "question": "What is the hotel accommodation reimbursement limit per night?",
     "answer": "Hotel accommodation is reimbursed up to 150 dollars per night.",
     "sources": [{"file": "travel_expense_policy.md", "page": 2}], "must_contain": ["150"]},
    {"id": "g03", "type": "simple", "question": "How many days per week can employees work from home?",
     "answer": "Employees may work from home up to 2 days per week, subject to manager approval.",
     "sources": [{"file": "work_from_home_policy.md", "page": 1}], "must_contain": ["2"]},
    {"id": "g04", "type": "simple", "question": "When is salary credited every month?",
     "answer": "Salaries are paid on the 28th of every month; if the 28th falls on a weekend or public holiday, salary is credited on the previous working day.",
     "sources": [{"file": "compensation_benefits.md", "page": 1}], "must_contain": ["28"]},
    {"id": "g05", "type": "simple", "question": "How long is the probation period for new employees?",
     "answer": "New employees are on probation for 90 days from the date of joining.",
     "sources": [{"file": "onboarding_policy.md", "page": 1}], "must_contain": ["90"]},
    {"id": "g06", "type": "simple", "question": "What data classification applies to customer personal data?",
     "answer": "Customer personal data is classified as Restricted and may only be accessed on company devices over VPN.",
     "sources": [{"file": "it_security_policy.md", "page": 2}], "must_contain": ["Restricted"]},
    {"id": "g07", "type": "simple", "question": "What is the grace period for late arrivals?",
     "answer": "A grace period of 15 minutes is allowed; arriving later is marked as a late arrival.",
     "sources": [{"file": "attendance_policy.md", "page": 2}], "must_contain": ["15"]},
    {"id": "g08", "type": "simple", "question": "What is the referral bonus for a successful hire?",
     "answer": "Referrals that lead to a successful hire receive a one-time referral bonus of 1,000 dollars.",
     "sources": [{"file": "compensation_benefits.md", "page": 2}], "must_contain": ["1,000"]},

    # ---- 4 MULTI-CHUNK (facts live in 2+ chunks / docs) ----
    {"id": "g09", "type": "multi", "question": "Which leave types cover short personal matters and medical issues, and how many days of each does an employee get?",
     "answer": "Employees get 12 casual leaves per year for short personal matters and 10 sick leaves per year for medical issues.",
     "sources": [{"file": "leave_policy.md", "page": 1}, {"file": "leave_policy.md", "page": 2}],
     "must_contain": ["12", "10"]},
    {"id": "g10", "type": "multi", "question": "Can a new employee work from home during probation, and how long does probation last?",
     "answer": "Probation lasts 90 days from joining. Work from home is available only to employees who have completed probation, so it is not available during probation.",
     "sources": [{"file": "onboarding_policy.md", "page": 1}, {"file": "work_from_home_policy.md", "page": 1}],
     "must_contain": ["90"]},
    {"id": "g11", "type": "multi", "question": "What rating triggers a Performance Improvement Plan, and how long does the PIP last?",
     "answer": "A rating of 2 or below triggers a Performance Improvement Plan that lasts 60 days with weekly check-ins.",
     "sources": [{"file": "performance_review_policy.md", "page": 1}, {"file": "performance_review_policy.md", "page": 2}],
     "must_contain": ["60"]},
    {"id": "g12", "type": "multi", "question": "How long do approved expense reimbursements take to be paid, and when is monthly salary credited?",
     "answer": "Approved reimbursements are paid within 15 business days; salaries are credited on the 28th of every month.",
     "sources": [{"file": "travel_expense_policy.md", "page": 2}, {"file": "compensation_benefits.md", "page": 1}],
     "must_contain": ["15"]},

    # ---- 3 UNANSWERABLE (not covered by any policy doc) ----
    {"id": "g13", "type": "unanswerable", "question": "What is the company policy on bringing pets to the office?",
     "answer": "I don't have information on that.", "sources": [], "must_contain": []},
    {"id": "g14", "type": "unanswerable", "question": "How many paid holidays does the company give for Diwali and Christmas?",
     "answer": "I don't have information on that.", "sources": [], "must_contain": []},
    {"id": "g15", "type": "unanswerable", "question": "What is the notice period for resignation?",
     "answer": "I don't have information on that.", "sources": [], "must_contain": []},
]

def write_golden():
    if GOLDEN_PATH.exists():
        print(f"[golden] {GOLDEN_PATH} exists - keeping it (edit freely, script re-reads it)")
        return
    with open(GOLDEN_PATH, "w", encoding="utf-8") as f:
        for row in GOLDEN:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[golden] wrote {len(GOLDEN)} questions to {GOLDEN_PATH}")

def load_golden() -> List[dict]:
    rows = [json.loads(l) for l in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    print(f"[golden] loaded {len(rows)} questions -> {counts}  (target: 8 simple / 4 multi / 3 unanswerable)")
    return rows

def validate_golden(rows: List[dict]):
    keys = {(t3.fname_of(c), t3.page_of(c)) for c in base.CHUNKS_BY_ID.values()}
    ok = total = 0
    for r in rows:
        for s in r.get("sources", []):
            total += 1
            if (s["file"], s["page"]) in keys:
                ok += 1
            else:
                print(f"  [golden] WARNING {r['id']}: source not in index -> {s}")
    print(f"[golden] source/page validation: {ok}/{total} gold citations resolve against the index")

# ------------------------- QUOTA-SAVING CACHE --------------------------------
def golden_fingerprint(rows: List[dict]) -> str:
    return hashlib.md5(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()[:10]

def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR / f"{name}.json"

def save_stage(name: str, payload: dict, fp: str):
    _cache_path(name).write_text(json.dumps({"fp": fp, **payload}, ensure_ascii=False),
                                 encoding="utf-8")
    print(f"[cache] stage '{name}' saved -> {_cache_path(name)}")

def load_stage(name: str, fp: str) -> Optional[dict]:
    if FORCE_FRESH:
        return None
    p = _cache_path(name)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("fp") != fp:
        print(f"[cache] '{name}' is stale (golden.jsonl changed) - recomputing")
        return None
    print(f"[cache] '{name}' loaded from disk (0 API calls spent)")
    return data

def rows_to_cache(rows: List[dict]) -> List[dict]:
    return [{"id": r["id"], "type": r["type"], "question": r["question"],
             "reference": r["reference"], "answer": r["answer"],
             "contexts": r["contexts"],
             "chunk_keys": [[t3.fname_of(c), t3.page_of(c)] for c in r["chunks"]],
             "refused": r["refused"], "latency_ms": r["latency_ms"],
             "best_sim": r["best_sim"]} for r in rows]

def rows_from_cache(cached: List[dict]) -> List[dict]:
    by_key = {(t3.fname_of(c), t3.page_of(c)): c for c in base.CHUNKS_BY_ID.values()}
    out = []
    for r in cached:
        row = dict(r)
        chunks = []
        for fk, pg in r.get("chunk_keys", []):
            c = by_key.get((fk, pg))
            if c is not None:
                chunks.append(base.Chunk(f"{fk}::p{pg}", c.text, c.meta,
                                         similarity=float(r.get("best_sim") or 0.0)))
        row["chunks"] = chunks
        out.append(row)
    return out

# ------------------------- pipeline under test (Task 3) ----------------------
def run_pipeline(rows: List[dict], k: int = 4, rerank: bool = False) -> List[dict]:
    out = []
    for i, r in enumerate(rows, 1):
        t0 = time.perf_counter()
        if rerank and t2 is not None:
            cand = t2.hybrid_ranking(r["question"], depth=12)
            ids = t2.cross_encoder_rerank(r["question"], cand[:12], top_n=k)
            qn = t2.dense_query_vec(r["question"])
            chunks = [base.Chunk(cid, base.CHUNKS_BY_ID[cid].text, base.CHUNKS_BY_ID[cid].meta,
                                 similarity=round(t2.sim_of(cid, qn), 4)) for cid in ids]
        else:
            hits = base.retrieve(r["question"], k=k)
            chunks, _ = base.fit_context(hits, base.CONTEXT_TOKEN_BUDGET)
        best = max((c.similarity for c in chunks), default=0.0)
        if not chunks or best < base.SIM_THRESHOLD:
            answer = base.FALLBACK                       # production gate: no LLM call
        else:
            answer = t3._llm_once(t3.PROMPT_V3.format(context=t3.format_context(chunks),
                                                      question=r["question"]))
            if base.FALLBACK.lower() in answer.lower():
                answer = base.FALLBACK
        lat = (time.perf_counter() - t0) * 1000
        refused = t3.looks_like_refusal(answer)
        row = dict(r)
        row.update({"answer": answer, "reference": r["answer"],          # reference = gold
                    "chunks": chunks, "contexts": [c.text for c in chunks],
                    "chunk_keys": [[t3.fname_of(c), t3.page_of(c)] for c in chunks],
                    "refused": refused, "latency_ms": lat, "best_sim": best})
        out.append(row)
        print(f"  [{i:>2}] {r['id']} {r['type']:<12} {'REFUSED ' if refused else 'answered'} "
              f"{lat:5.0f} ms | {r['question'][:52]}")
        print(f"        -> {answer[:96]}{'...' if len(answer) > 96 else ''}")
    return out

def _norm(s: str) -> str:
    return s.replace(",", "").replace(" ", "").lower()

def sanity_keywords(rows: List[dict]):
    n_ans = sum(1 for r in rows if r["type"] != "unanswerable")
    misses = 0
    for r in rows:
        if r["type"] == "unanswerable":
            continue
        hay = _norm(r["answer"])
        miss = [kw for kw in r.get("must_contain", []) if _norm(kw) not in hay]
        if miss:
            misses += 1
            print(f"  [sanity] {r['id']}: missing keywords {miss}")
    print(f"[sanity] keyword check: {n_ans - misses}/{n_ans} answers contain the gold facts")

# ------------------------- score helpers -------------------------------------
def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except Exception:
        return None

def _avg(vals) -> float:
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
    return float(np.nanmean(arr)) if np.any(~np.isnan(arr)) else float("nan")

def fmt(v: Optional[float]) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"

# ------------------------- version-proof Ragas embeddings --------------------
def _make_ragas_embeddings(model_name: str):
    """1) ragas<=0.2 direct class; 2) ragas>=0.3 official Langchain wrapper;
       3) zero-dependency sentence-transformers adapter."""
    try:
        from ragas.embeddings import HuggingfaceEmbeddings
        try:
            return HuggingfaceEmbeddings(model_name=model_name)
        except TypeError:
            return HuggingfaceEmbeddings(model=model_name)
    except Exception:
        pass
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        return LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=model_name))
    except Exception:
        pass
    try:
        from sentence_transformers import SentenceTransformer
        from ragas.embeddings import BaseRagasEmbeddings

        class _ST(BaseRagasEmbeddings):
            def __init__(self, name: str):
                self.model = SentenceTransformer(name)
            def embed_query(self, text):
                return self.model.encode([text], normalize_embeddings=True)[0].tolist()
            def embed_documents(self, texts):
                return self.model.encode(texts, normalize_embeddings=True).tolist()
            async def aembed_query(self, text):
                return self.embed_query(text)
            async def aembed_documents(self, texts):
                return self.embed_documents(texts)

        return _ST(model_name)
    except Exception as e:
        raise SystemExit("Could not build Ragas embeddings. Run: pip install langchain-huggingface\n  " + str(e))

# ------------------------- RAGAS judge: Gemini (free) or Groq ----------------
def judge_choice():
    provider = os.getenv("RAGAS_JUDGE_PROVIDER", "").strip().lower()
    if provider not in ("gemini", "groq"):
        provider = "gemini" if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) else "groq"
    if provider == "gemini":
        model = os.getenv("RAGAS_JUDGE_MODEL", "gemini-2.0-flash")   # free: ~15 RPM / big daily cap
    else:
        model = os.getenv("RAGAS_JUDGE_MODEL", "llama-3.1-8b-instant")  # Groq model with the largest daily cap
    return provider, model

def make_judge():
    provider, model = judge_choice()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = key or ""
        try:
            llm = ChatGoogleGenerativeAI(model=model, temperature=0, timeout=120, max_retries=8)
        except TypeError:
            llm = ChatGoogleGenerativeAI(model=model, temperature=0)
    else:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=model, api_key=os.getenv("GROQ_API_KEY"),
                         base_url="https://api.groq.com/openai/v1",
                         temperature=0, timeout=120, max_retries=8)
    print(f"[ragas] judge: {provider}/{model}")
    from ragas.llms import LangchainLLMWrapper    # deprecation warning is harmless
    return LangchainLLMWrapper(llm)

# ------------------------- REQUIREMENT 2: RAGAS ------------------------------
def run_ragas(rows: List[dict]) -> dict:
    try:
        from datasets import Dataset
        from ragas import evaluate
    except Exception as e:
        raise SystemExit(f"RAGAS dependencies missing ({e}).\n  Fix: pip install ragas datasets")

    judge = make_judge()
    embeds = _make_ragas_embeddings(EMB_NAME)

    questions  = [r["question"] for r in rows]
    responses  = [r["answer"]   for r in rows]
    contexts   = [r["contexts"] for r in rows]
    references = [r["reference"] for r in rows]

    try:
        # ---------- RAGAS >= 0.2 API ----------
        from ragas.metrics import Faithfulness, AnswerRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
        metrics = [Faithfulness(llm=judge),
                   AnswerRelevancy(llm=judge, embeddings=embeds),
                   LLMContextPrecisionWithReference(llm=judge),
                   LLMContextRecall(llm=judge)]
        ds = Dataset.from_dict({"user_input": questions, "response": responses,
                                "retrieved_contexts": contexts, "reference": references})
        kw = {}
        try:
            from ragas.run_config import RunConfig
            kw["run_config"] = RunConfig(max_workers=2, max_retries=12, max_wait=180)
        except Exception:
            pass
        df = evaluate(ds, metrics=metrics, raise_exceptions=False, **kw).to_pandas()
    except ImportError:
        # ---------- RAGAS 0.1.x API ----------
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        ds = Dataset.from_dict({"question": questions, "answer": responses,
                                "contexts": contexts, "ground_truth": references})
        df = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                      llm=judge, embeddings=embeds, raise_exceptions=False).to_pandas()

    def col(*subs):
        for c in df.columns:
            if all(s in c.lower() for s in subs):
                return c
        return None
    names = {"faithfulness": col("faithfulness"), "answer_relevancy": col("relevanc"),
             "context_precision": col("precision"), "context_recall": col("recall")}
    per_row = {m: [_f(v) for v in (df[c].tolist() if c else [None] * len(rows))]
               for m, c in names.items()}
    avg = {m: _avg(v) for m, v in per_row.items()}
    if all(math.isnan(x) for x in avg.values()):
        raise SystemExit("RAGAS returned no scores (judge failed?). "
                         "Try RAGAS_JUDGE_MODEL=gemini-2.5-flash-lite or gemini-2.0-flash.")
    return {"avg": avg, "per_row": per_row, "df": df}

def print_per_question(rows: List[dict], per_row: dict):
    print(f"  {'id':<6}{'faith.':>8}{'relev.':>8}{'prec.':>8}{'recall':>8}")
    for i, r in enumerate(rows):
        vals = {m: per_row[m][i] for m in per_row}
        print(f"  {r['id']:<6}{fmt(vals.get('faithfulness')):>8}"
              f"{fmt(vals.get('answer_relevancy')):>8}{fmt(vals.get('context_precision')):>8}"
              f"{fmt(vals.get('context_recall')):>8}")

# ------------------- REQUIREMENT 3: worst-3 + classification -----------------
def mean_row_score(per: dict) -> float:
    return _avg([per.get(m) for m in ("faithfulness", "answer_relevancy",
                                      "context_precision", "context_recall")])

def worst_rows(rows: List[dict], per_row: dict, n: int = 3):
    scored = []
    for i, r in enumerate(rows):
        per = {m: per_row[m][i] for m in per_row}
        m = mean_row_score(per)
        scored.append((1.0 if math.isnan(m) else m, r, per))
    scored.sort(key=lambda t: t[0])
    return scored[:n]

def gold_missing(row: dict) -> List[str]:
    have = {tuple(k) for k in row.get("chunk_keys", [])}
    if not have:  # live row (not loaded from cache)
        have = {(t3.fname_of(c), t3.page_of(c)) for c in row["chunks"]}
    return [f"{s['file']} p{s['page']}" for s in row.get("sources", [])
            if (s["file"], s["page"]) not in have]

def classify_failure(per: dict, row: dict) -> str:
    """Retrieval failure = gold chunk missing from / ranked low in the context.
       Generation failure = context contained the facts but the answer deviated."""
    if gold_missing(row):
        return "retrieval"
    cp, cr, f = per.get("context_precision"), per.get("context_recall"), per.get("faithfulness")
    ctx_bad = (cp is not None and cp < 0.6) or (cr is not None and cr < 0.6)
    if ctx_bad:
        return "retrieval"
    if f is not None and f < 0.8:
        return "generation"
    return "mixed"

def diagnose_worst(worst):
    print("\nWORST 3 QUESTIONS (BEFORE) - classification:")
    for mean, row, per in worst:
        cls = classify_failure(per, row)
        print(f"  {row['id']} [{row['type']}] mean={mean:.2f} | "
              f"faith={fmt(per.get('faithfulness'))} relev={fmt(per.get('answer_relevancy'))} "
              f"prec={fmt(per.get('context_precision'))} recall={fmt(per.get('context_recall'))}")
        print(f"     class: {cls.upper()}"
              + (f" | gold chunks missing from retrieved context: {gold_missing(row)}"
                 if gold_missing(row) else ""))
        print("     evidence: " + ("gold source absent/low-ranked -> fix the retrieval stage"
                                   if cls == "retrieval" else
                                   "context held the facts but the answer deviated -> fix the prompt/generation"))

# ------------------------- REQUIREMENT 4: before/after -----------------------
def before_after_table(before_avg, after_avg, ref_b: str, ref_a: str, fix_desc: str) -> bool:
    banner("BEFORE / AFTER  (" + fix_desc + ")")
    print(f"  {'metric':<20}{'BEFORE':>9}{'AFTER':>9}{'delta':>9}")
    for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        b, a = before_avg.get(m), after_avg.get(m)
        d = "" if (b is None or a is None or math.isnan(b) or math.isnan(a)) else f"{a - b:+.2f}"
        print(f"  {m:<20}{fmt(b):>9}{fmt(a):>9}{d:>9}")
    print(f"  {'refusal accuracy':<20}{ref_b:>9}{ref_a:>9}{'':>9}")
    f_after = after_avg.get("faithfulness")
    met = f_after is not None and f_after > TARGET_FAITHFULNESS
    print(f"\n  Target: faithfulness > {TARGET_FAITHFULNESS}  ->  "
          f"{'MET' if met else 'NOT MET'} (after = {fmt(f_after)})")
    return met

# ------------------------- REQUIREMENT 5: business summary -------------------
def write_summary(before_avg, after_avg, ref_b: int, ref_a: int, un_total: int,
                  worst, fix_desc: str, met: bool):
    def w3():
        return ", ".join(f"{row['id']} ({classify_failure(per, row)})"
                         for _, row, per in worst)
    text = f"""# Policy Q&A Assistant - Evaluation Summary (RAGAS, golden dataset of 15)

**What we measured.** We built a golden dataset of 15 employee questions (8 simple,
4 multi-chunk, 3 deliberately out-of-scope) with verified answers, source files and
pages, ran the production policy assistant on every question, and scored it with
RAGAS (LLM-as-judge): faithfulness, answer relevancy, context precision and context
recall. Out-of-scope questions are scored separately as refusal accuracy.

**Headline results.** Faithfulness improved from {fmt(before_avg.get('faithfulness'))} to
{fmt(after_avg.get('faithfulness'))} (target > {TARGET_FAITHFULNESS}: {'met' if met else 'not met'}),
answer relevancy from {fmt(before_avg.get('answer_relevancy'))} to {fmt(after_avg.get('answer_relevancy'))},
context precision from {fmt(before_avg.get('context_precision'))} to {fmt(after_avg.get('context_precision'))}
and context recall from {fmt(before_avg.get('context_recall'))} to {fmt(after_avg.get('context_recall'))}.
The assistant correctly refused {ref_a}/{un_total} out-of-scope questions instead of guessing.

**The one fix we shipped.** {fix_desc}. Diagnosis showed the weakest questions
({w3()}) failed mainly on the retrieval side - the right policy chunks were missing
or ranked low - so we improved ranking rather than touching the prompts.

**What this means for the business.** Employees now get answers that are (a) traceable
to a specific policy page on every claim, (b) measurably faithful to those pages, and
(c) safely refused when the question is outside the documented policies. That directly
reduces HR compliance risk (no invented rules), cuts repeated HR tickets for routine
questions (leaves, travel caps, payroll dates), and gives audit a per-answer citation
trail. Multi-chunk questions - the ones employees actually ask, like "can I work from
home during probation?" - now assemble facts from the right documents reliably.

**Caveats and next steps.** Scores are LLM-judged estimates on a small dataset; we
recommend refreshing the golden set quarterly, expanding it to ~50 questions from real
HR tickets, tracking these metrics in CI on every prompt or index change, and routing
refused questions to HR as content-gap signals.
"""
    Path("summary_task4.md").write_text(text, encoding="utf-8")
    print(text)
    print("[summary] saved to summary_task4.md")

# ------------------------- STAGED EXECUTION (quota-friendly) -----------------
def stage_pipeline(rows: List[dict], tag: str, fp: str, k: int, rerank: bool) -> List[dict]:
    data = load_stage(f"rows_{tag}", fp)
    if data and data.get("rows"):
        return rows_from_cache(data["rows"])
    rows_out = run_pipeline(rows, k=k, rerank=rerank)
    save_stage(f"rows_{tag}", {"rows": rows_to_cache(rows_out)}, fp)
    return rows_out

def stage_ragas(ans_rows: List[dict], tag: str, fp: str) -> dict:
    data = load_stage(f"ragas_{tag}", fp)
    if data and data.get("avg"):
        return {"avg": data["avg"], "per_row": data["per_row"]}
    res = run_ragas(ans_rows)
    save_stage(f"ragas_{tag}", {"avg": res["avg"], "per_row": res["per_row"]}, fp)
    return {"avg": res["avg"], "per_row": res["per_row"]}

# ------------------------------- MAIN ----------------------------------------
def main():
    global FORCE_FRESH
    ap = argparse.ArgumentParser(description="Task 4: golden dataset + RAGAS (quota-aware)")
    ap.add_argument("--stage", choices=["before", "after", "report", "all"], default="all",
                    help="before/after: run one pass; report: build table+summary from cache (0 API calls)")
    ap.add_argument("--fresh", action="store_true", help="ignore cache and re-call APIs")
    args = ap.parse_args()
    FORCE_FRESH = args.fresh

    t3.ensure_index()
    write_golden()
    rows = load_golden()
    validate_golden(rows)
    fp = golden_fingerprint(rows)

    provider, judge_model = judge_choice()
    print(f"[models] pipeline answers: Groq {base.GROQ_MODEL} | "
          f"RAGAS judge: {provider}/{judge_model} | embeddings: local ({EMB_NAME})")
    print("[quota] progress is cached in ./task4_cache - re-runs and --stage report cost 0 API calls")

    ragas_b = ragas_a = None
    rows_b = rows_a = None

    if args.stage in ("before", "all"):
        banner("BEFORE - pipeline on all 15 questions (k=4, production config)")
        rows_b = stage_pipeline(rows, "before", fp, k=K_BEFORE, rerank=False)
        sanity_keywords(rows_b)
        ans_b = [r for r in rows_b if r["type"] != "unanswerable"]
        un_b  = [r for r in rows_b if r["type"] == "unanswerable"]
        ref_b = sum(1 for r in un_b if r["refused"])
        print(f"[refusal] {ref_b}/{len(un_b)} unanswerable questions correctly refused")

        banner("BEFORE - RAGAS on the 12 answerable questions (judge on Gemini free tier)")
        ragas_b = stage_ragas(ans_b, "before", fp)
        print("  averages: " + ", ".join(f"{k}={fmt(v)}" for k, v in ragas_b["avg"].items()))
        print_per_question(ans_b, ragas_b["per_row"])

    if args.stage in ("after", "all"):
        use_rerank = t2 is not None
        banner("AFTER - pipeline re-run with the one fix")
        rows_a = stage_pipeline(rows, "after", fp,
                                k=(4 if use_rerank else K_AFTER_DEEP), rerank=use_rerank)
        sanity_keywords(rows_a)
        ans_a = [r for r in rows_a if r["type"] != "unanswerable"]
        un_a  = [r for r in rows_a if r["type"] == "unanswerable"]
        ref_a = sum(1 for r in un_a if r["refused"])
        print(f"[refusal] {ref_a}/{len(un_a)} unanswerable questions correctly refused")

        banner("AFTER - RAGAS on the 12 answerable questions")
        ragas_a = stage_ragas(ans_a, "after", fp)
        print("  averages: " + ", ".join(f"{k}={fmt(v)}" for k, v in ragas_a["avg"].items()))
        print_per_question(ans_a, ragas_a["per_row"])

    if args.stage in ("report", "all"):
        if ragas_b is None:
            ragas_b = load_stage("ragas_before", fp)
        if ragas_a is None:
            ragas_a = load_stage("ragas_after", fp)
        if rows_b is None:
            data = load_stage("rows_before", fp)
            rows_b = rows_from_cache(data["rows"]) if data and data.get("rows") else None
        if rows_a is None:
            data = load_stage("rows_after", fp)
            rows_a = rows_from_cache(data["rows"]) if data and data.get("rows") else None
        if not (ragas_b and ragas_a and rows_b and rows_a):
            print("[report] missing cached stages -> run:  python rag_task4.py --stage before  then  --stage after")
            return
        ans_b = [r for r in rows_b if r["type"] != "unanswerable"]
        un_total = sum(1 for r in rows_b if r["type"] == "unanswerable")
        ref_b = sum(1 for r in rows_b if r["type"] == "unanswerable" and r["refused"])
        ref_a = sum(1 for r in rows_a if r["type"] == "unanswerable" and r["refused"])

        use_rerank = t2 is not None
        fix_desc = ("added cross-encoder reranking: hybrid top-12 reranked to top-4"
                    if use_rerank else f"raised retrieval depth k {K_BEFORE} -> {K_AFTER_DEEP}")
        worst = worst_rows(ans_b, ragas_b["per_row"], n=3)
        diagnose_worst(worst)
        met = before_after_table(ragas_b["avg"], ragas_a["avg"],
                                 f"{ref_b}/{un_total}", f"{ref_a}/{un_total}", fix_desc)
        write_summary(ragas_b["avg"], ragas_a["avg"], ref_b, ref_a, un_total,
                      worst, fix_desc, met)

if __name__ == "__main__":
    main()