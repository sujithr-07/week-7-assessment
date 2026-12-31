import os
import re
import sys
import hashlib
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from openai import OpenAI

#  CONFIG 
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")   # free on Groq

DATA_DIR      = Path("data/policies")
CHROMA_DIR    = Path("chroma_store")
COLLECTION    = "policies"
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"        # local, free

CHUNK_CHARS   = 850     # max chunk size (chars)
CHUNK_OVERLAP = 120     # overlap between chunks (chars)
SIM_THRESHOLD = 0.35    # cosine gate for the fallback (tune 0.30-0.45)
CONTEXT_TOKEN_BUDGET = 1200
RRF_K         = 60      # reciprocal-rank-fusion constant
FALLBACK      = "I don't have information on that."

SYSTEM_PROMPT = """You are a company Policy Q&A Assistant.
Answer ONLY using the context provided below.
Rules:
1. Use only facts present in the context. Never use outside knowledge or assumptions.
2. If the context does not contain the answer, reply with exactly: I don't have information on that.
3. Cite the reference numbers of the context blocks you used, e.g. [1] or [2][4].
4. Be concise: 1-3 sentences."""

#  DATA CLASSES 
@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    raw: str

@dataclass
class Chunk:
    id: str
    text: str
    meta: dict
    similarity: float = 0.0

#  SAMPLE DOCS (10 > 8 required) 
SAMPLE_DOCS = {
"leave_policy.md": """# Leave Policy

## Annual Leave
Employees are entitled to 18 days of paid annual leave per calendar year. Annual leave accrues at 1.5 days per month and must be planned with your manager at least 7 days in advance. A maximum of 5 unused annual leave days may be carried forward to the next year.

## Casual Leave
Employees receive 12 casual leaves per year for short personal matters such as family errands or urgent personal work. Casual leave can be taken in units of half a day or one full day, and no more than 3 casual leaves may be taken continuously. Casual leave does not carry forward to the next year.

## Sick Leave
Employees are entitled to 10 paid sick leaves per year. Sick leave of 3 or more consecutive days requires a medical certificate. Unused sick leave can be carried forward up to a maximum of 15 days.

## Approval Process
All leave requests must be filed in the HRMS portal. Leave of more than 5 consecutive working days requires HR approval in addition to manager approval. Unapproved absence is treated as loss of pay.
""",
"work_from_home_policy.md": """# Work From Home Policy

## Eligibility
All full-time employees who have completed probation are eligible for work from home. Interns and contractors are not eligible unless approved by their department head.

## Weekly Limit
Employees may work from home for up to 2 days per week, subject to manager approval. Additional remote days require written approval from the department head.

## Core Hours and Availability
Employees working from home must be available during core hours from 10:00 to 16:00, respond to messages within 30 minutes during working hours, and join scheduled video meetings with the camera on.

## Equipment and Internet
The company provides a laptop to all employees. A one-time home office setup allowance of 200 dollars is available for chairs, desks, or peripherals. Internet expenses are not reimbursed.
""",
"attendance_policy.md": """# Attendance and Working Hours Policy

## Working Hours
Standard working hours are 9:00 to 18:00, Monday to Friday, with a 1-hour lunch break. The expected working time is 40 hours per week.

## Core Hours
Core collaboration hours are 11:00 to 16:00. Meetings should be scheduled within core hours wherever possible.

## Late Arrivals
A grace period of 15 minutes is allowed. Arriving later than 15 minutes is marked as a late arrival. Three late arrivals in a month are counted as one half day of casual leave.

## Weekly Offs and Holidays
Saturday and Sunday are weekly offs. The official holiday calendar is published by HR each December for the following year.
""",
"code_of_conduct.md": """# Code of Conduct

## Professional Behaviour
Employees must treat colleagues, customers, and vendors with respect. Discrimination or harassment of any kind is a zero-tolerance offence leading to disciplinary action up to termination.

## Conflict of Interest
Employees must disclose any personal financial interest in a supplier, competitor, or customer to their manager and the Compliance team. Outside employment requires written HR approval.

## Company Assets
Company laptops, badges, and data must be used only for business purposes. Misuse of company assets may result in cost recovery and disciplinary action.

## Disciplinary Action
Minor violations result in a written warning. Repeated or severe violations are reviewed by the disciplinary committee and may lead to suspension or termination.
""",
"travel_expense_policy.md": """# Travel and Expense Policy

## Pre-Approval
All business travel requires pre-approval from your manager through the expense tool before booking. Travel booked without pre-approval may not be reimbursed.

## Flights and Trains
Flights must be booked in economy class. For journeys shorter than 6 hours, only train or economy flights are allowed. Business class requires CFO approval.

## Hotels and Daily Limits
Hotel accommodation is reimbursed up to 150 dollars per night. Meal expenses are reimbursed up to 50 dollars per day. Local travel is reimbursed at actuals with receipts.

## Receipts and Reimbursement
Receipts are mandatory for any expense above 25 dollars. Expense reports must be submitted within 30 days of the trip. Approved reimbursements are paid within 15 business days.
""",
"it_security_policy.md": """# IT and Security Policy

## Passwords and Access
Passwords must be at least 12 characters long and changed every 90 days. Multi-factor authentication is mandatory for email, VPN, and all internal tools. Credentials must never be shared.

## Phishing and Suspicious Emails
If you receive a suspicious email, do not click any links or attachments. Report it to the IT security team immediately using the Report Phishing button within 1 hour of receiving it. Never share OTPs or passwords with anyone, including IT staff.

## Devices and Encryption
All laptops must have full-disk encryption and the managed endpoint agent installed. Lost or stolen devices must be reported to IT within 24 hours so the device can be wiped remotely.

## Data Classification
Data is classified as Public, Internal, Confidential, or Restricted. Customer personal data is Restricted and may only be accessed on company devices over VPN.
""",
"compensation_benefits.md": """# Compensation and Benefits

## Pay Cycle
Salaries are paid on the 28th of every month. If the 28th falls on a weekend or public holiday, salary is credited on the previous working day.

## Health Insurance
All employees are covered under group health insurance of 50,000 dollars per year, extending to the employee, spouse, and two children. Parents can be added with a monthly premium deduction.

## Bonuses
An annual performance bonus of up to 10 percent of annual salary is paid each April based on the latest review rating. Referrals that lead to a successful hire receive a one-time bonus of 1,000 dollars.

## Provident Fund
A provident fund contribution of 12 percent of basic salary is deducted monthly and matched by the company.
""",
"performance_review_policy.md": """# Performance Review Policy

## Review Cycle
Performance reviews are conducted twice a year, in March (H1) and September (H2). Each review covers goal achievement, competencies, and values.

## Rating Scale
Ratings range from 1 to 5: 5 is Exceptional, 4 is Exceeds Expectations, 3 is Meets Expectations, 2 is Needs Improvement, 1 is Unsatisfactory. Ratings are calibrated across teams before release.

## Improvement Plan
An employee rated 2 or below is placed on a Performance Improvement Plan for 60 days with weekly check-ins. Successful completion returns the employee to the standard cycle.

## Promotion
Promotions are considered once a year in April and require a rating of 4 or above in the two most recent review cycles.
""",
"grievance_policy.md": """# Grievance Redressal Policy

## Raising a Grievance
Employees can raise grievances anonymously through the ethics portal or by writing to the HR grievance officer. Every grievance receives an acknowledgment within 2 working days.

## Investigation Timeline
Grievances are investigated and closed within 30 days. Harassment complaints are handled by the Internal Committee within 90 days as per law.

## Non-Retaliation
Retaliation against anyone raising a grievance in good faith is a serious violation and leads to disciplinary action.

## Escalation
If unresolved, a grievance can be escalated to the HR Head and then to the Ombudsperson, whose decision is final.
""",
"onboarding_policy.md": """# Onboarding and Probation Policy

## Probation Period
New employees are on probation for 90 days from the date of joining. Probation may be extended once by up to 30 days based on performance feedback.

## Confirmation
On successful completion of probation, the manager confirms the employee in the HRMS and a confirmation letter is issued within 10 working days.

## Documents
New joiners must submit identity proof, address proof, educational certificates, and previous employment documents within 15 days of joining.

## Buddy Program
Every new joiner is assigned an onboarding buddy for the first 60 days to help with tools, processes, and culture.
""",
}

#  EMBEDDINGS (local, free) 
_MODEL = None
def embed_texts(texts: List[str]) -> np.ndarray:
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        print(f"[embeddings] loading '{EMBED_MODEL}' (first run downloads ~90MB)...")
        _MODEL = SentenceTransformer(EMBED_MODEL)
    return _MODEL.encode(texts, batch_size=64, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False).astype("float32")

_TIKENC = None
def _est_tokens(text: str) -> int:
    """Token estimate: tiktoken (cl100k) if installed, else ~4 chars/token heuristic."""
    global _TIKENC
    if _TIKENC is None:
        try:
            import tiktoken
            _TIKENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKENC = False
    if _TIKENC:
        return len(_TIKENC.encode(text))
    return max(1, (len(text) + 3) // 4)

#  VECTOR STORE 
class VectorStore:
    """Persistent Chroma collection with cosine space + upsert = idempotency."""
    def __init__(self, path: Path = CHROMA_DIR, name: str = COLLECTION):
        self.client = chromadb.PersistentClient(path=str(path),
                                                settings=Settings(anonymized_telemetry=False))
        # chroma >= 1.x alternative: configuration={"hnsw": {"space": "cosine"}}
        self.col = self.client.get_or_create_collection(name=name,
                                                        metadata={"hnsw:space": "cosine"})
    def count(self) -> int:
        return self.col.count()
    def upsert(self, ids, embeddings, documents, metadatas):
        self.col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    def query(self, q_emb: List[float], n: int) -> List[Chunk]:
        n = max(1, min(n, self.count()))
        res = self.col.query(query_embeddings=[q_emb], n_results=n,
                             include=["documents", "metadatas", "distances"])
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                        res["metadatas"][0], res["distances"][0]):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))   # cosine distance -> similarity
            out.append(Chunk(cid, doc, meta, similarity=round(sim, 4)))
        return out
    def get_all(self):
        return self.col.get(include=["documents", "metadatas", "embeddings"])

STORE = VectorStore()

#  1) LOAD + PARSE 
def ensure_docs() -> List[str]:
    """Write the 10 sample policy files once; user-added .md/.txt files are picked up too."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    created = []
    for name, content in SAMPLE_DOCS.items():
        p = DATA_DIR / name
        if not p.exists():
            p.write_text(content.strip() + "\n", encoding="utf-8")
            created.append(name)
    return created

def load_documents(docs_dir: Path = DATA_DIR) -> List[Document]:
    docs = []
    for path in sorted(list(docs_dir.glob("*.md")) + list(docs_dir.glob("*.txt"))):
        raw = path.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", raw, flags=re.M)
        title = m.group(1).strip() if m else path.stem.replace("_", " ").title()
        docs.append(Document(doc_id=path.stem.lower(), title=title, path=str(path), raw=raw))
    return docs

def parse_sections(raw: str) -> List[Tuple[str, str]]:
    """Split markdown on '#' headings -> [(section_heading, section_body)]."""
    sections, cur_h, cur = [], "(Introduction)", []
    for line in raw.splitlines():
        if re.match(r"^\s*#{1,6}\s+", line):
            if cur and "".join(cur).strip():
                sections.append((cur_h, "\n".join(cur).strip()))
            cur_h, cur = re.sub(r"^\s*#{1,6}\s+", "", line).strip(), []
        else:
            cur.append(line)
    if cur and "".join(cur).strip():
        sections.append((cur_h, "\n".join(cur).strip()))
    return sections

#  2) CHUNK --
def _hard_split(text: str, size: int, overlap: int) -> List[str]:
    pieces, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            ws = text.rfind(" ", start + int(size * 0.6), end)
            if ws != -1:
                end = ws
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return pieces

def _tail(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    cut = text[-n:]
    sp = cut.find(" ")
    return cut[sp + 1:] if sp != -1 else cut

def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Paragraph-aware packing with tail overlap; hard-splits oversized paragraphs."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(p) > size:
            if buf:
                chunks.append(buf.strip()); buf = ""
            chunks.extend(_hard_split(p, size, overlap))
            continue
        if buf and len(buf) + len(p) + 2 > size:
            chunks.append(buf.strip())
            buf = _tail(buf, overlap) + "\n\n" + p
        else:
            buf = (buf + "\n\n" + p) if buf else p
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if c]

def _slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s or "sec"

def make_chunk_id(doc_id: str, section: str, idx: int, text: str) -> str:
    """STABLE ID: deterministic hash of (doc, section, index, content).
    Same content across runs -> same id -> upsert is a no-op (idempotent)."""
    h = hashlib.sha1(f"{doc_id}|{section}|{text}".encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}::{_slug(section)[:32]}::{idx:03d}::{h}"

def chunk_documents(docs: List[Document]) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in docs:
        idx = 0
        for heading, body in parse_sections(doc.raw):
            for piece in chunk_text(body):
                cid = make_chunk_id(doc.doc_id, heading, idx, piece)
                meta = {"doc_id": doc.doc_id, "doc_title": doc.title, "section": heading,
                        "chunk_index": idx, "source": doc.path, "chars": len(piece)}
                chunks.append(Chunk(id=cid, text=piece, meta=meta))
                idx += 1
    seen: Dict[str, Chunk] = {}
    for c in chunks:                       # dedupe identical chunks within the run
        seen.setdefault(c.id, c)
    return list(seen.values())

#  3) EMBED + 4) STORE 
def ids_hash(chunks: List[Chunk]) -> str:
    h = hashlib.sha1()
    for c in chunks:
        h.update(c.id.encode("utf-8"))
    return h.hexdigest()[:12]

def build_index() -> dict:
    """load -> parse -> chunk -> embed -> store. Safe to run any number of times."""
    docs = load_documents()
    chunks = chunk_documents(docs)
    embeddings = embed_texts([c.text for c in chunks])
    STORE.upsert(ids=[c.id for c in chunks],
                 embeddings=embeddings.tolist(),
                 documents=[c.text for c in chunks],
                 metadatas=[c.meta for c in chunks])
    refresh_derived()                                   # rebuild BM25 + vector matrix
    return {"docs": len(docs), "chunks": len(chunks),
            "collection_count": STORE.count(), "ids_hash": ids_hash(chunks)}

#  DERIVED SEARCH STRUCTURES 
CHUNKS_BY_ID: Dict[str, Chunk] = {}
EMB_MATRIX: np.ndarray = np.zeros((0, 1), dtype="float32")
ID2ROW: Dict[str, int] = {}
BM25 = None

def refresh_derived():
    """Rebuild BM25 index + in-memory normalized vector matrix from the store."""
    global CHUNKS_BY_ID, EMB_MATRIX, ID2ROW, BM25
    data = STORE.get_all()
    ids, docs_, metas = data["ids"], data["documents"], data["metadatas"]
    CHUNKS_BY_ID = {cid: Chunk(cid, d, m) for cid, d, m in zip(ids, docs_, metas)}
    ID2ROW = {cid: i for i, cid in enumerate(ids)}
    if len(ids) == 0:
        EMB_MATRIX, BM25 = np.zeros((0, 1), dtype="float32"), None
        return
    embs = np.asarray(data["embeddings"], dtype="float32")
    norms = np.linalg.norm(embs, axis=1, keepdims=True); norms[norms == 0] = 1.0
    EMB_MATRIX = embs / norms
    corpus = [re.findall(r"[a-z0-9]+", d.lower()) for d in docs_]
    BM25 = BM25Okapi(corpus)

#  ADVANCED RETRIEVAL (hybrid + RRF) -
def bm25_search(question: str, n: int) -> List[str]:
    if BM25 is None:
        return []
    toks = re.findall(r"[a-z0-9]+", question.lower())
    if not toks:
        return []
    scores = BM25.get_scores(toks)
    ids = list(CHUNKS_BY_ID.keys())
    order = np.argsort(-scores)[:n]
    return [ids[i] for i in order if scores[i] > 0]

def retrieve(question: str, k: int = 4) -> List[Chunk]:
    """Hybrid retrieval: dense cosine top-N + BM25 top-N -> Reciprocal Rank Fusion -> top-k."""
    total = STORE.count()
    if total == 0:
        raise RuntimeError("Vector store is empty - run build_index() first.")
    q = embed_texts([question])[0]
    qn = q / (np.linalg.norm(q) + 1e-12)
    n = min(max(20, 2 * k), total)
    dense = STORE.query(qn.tolist(), n)                 # semantic candidates
    bm = bm25_search(question, n)                       # keyword candidates
    fused = defaultdict(float)
    for rank, c in enumerate(dense):
        fused[c.id] += 1.0 / (RRF_K + rank + 1)
    for rank, cid in enumerate(bm):
        fused[cid] += 1.0 / (RRF_K + rank + 1)
    fused_ids = [cid for cid, _ in sorted(fused.items(), key=lambda kv: -kv[1])[:k]]
    if dense and dense[0].id not in fused_ids:          # safeguard: keep best dense hit
        fused_ids = fused_ids[:-1] + [dense[0].id]
    dense_sim = {c.id: c.similarity for c in dense}
    out = []
    for cid in fused_ids:
        c = CHUNKS_BY_ID[cid]
        sim = dense_sim.get(cid)
        if sim is None:                                 # BM25-only hit: compute exact cosine
            sim = round(float(EMB_MATRIX[ID2ROW[cid]] @ qn), 4)
        out.append(Chunk(cid, c.text, c.meta, similarity=sim))
    return out

#  fit_context (token budget) --
def _render_block(i: int, c: Chunk) -> str:
    return f"[{i}] ({c.meta['doc_title']} - {c.meta['section']})\n{c.text}"

def fit_context(chunks: List[Chunk], budget: int) -> Tuple[List[Chunk], int]:
    """Pack chunks in relevance order until the token budget is reached.
    Always keeps at least the top-ranked chunk. Returns (kept_chunks, tokens_used)."""
    kept, used = [], 0
    for i, c in enumerate(chunks, 1):
        t = _est_tokens(_render_block(i, c))
        if kept and used + t > budget:
            break
        kept.append(c)
        used += t
    return kept, used

#  LLM (Groq, free gpt-oss) -
_CLIENT = None
def _groq_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY missing - put it in your .env file.")
        _CLIENT = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    return _CLIENT

def _clean_llm_text(text: str) -> str:
    """gpt-oss may emit channel markers; keep only the final message."""
    if "<|message|>" in text:
        text = text.split("<|message|>")[-1]
    text = re.sub(r"<\|[^|>]*\|>", "", text)
    text = re.sub(r"^\s*(?:final|assistant)\s*", "", text, flags=re.I)
    return text.strip()

def _call_llm(system: str, user: str) -> str:
    resp = _groq_client().chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.0,
        max_tokens=1024,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        extra_body={"reasoning_effort": "low"},          # gpt-oss on Groq
    )
    return _clean_llm_text(resp.choices[0].message.content or "")

#  ANSWER with FALLBACK --
def answer(question: str, k: int = 4, return_info: bool = False):
    """embed -> retrieve -> (score gate) -> fit_context -> prompt -> LLM.
    If the best similarity is below SIM_THRESHOLD, returns the fallback string
    WITHOUT calling the LLM."""
    hits = retrieve(question, k=k)
    best = max((h.similarity for h in hits), default=0.0)
    info = {"question": question, "k": k, "best_sim": best, "kept": [],
            "context_tokens": 0, "fallback": None, "sources": []}

    #  FALLBACK GATE: no LLM call when the corpus clearly has no match 
    if not hits or best < SIM_THRESHOLD:
        info["fallback"] = f"score gate: best_sim={best:.3f} < threshold {SIM_THRESHOLD}"
        return (FALLBACK, info) if return_info else FALLBACK

    kept, used = fit_context(hits, CONTEXT_TOKEN_BUDGET)
    info["kept"], info["context_tokens"] = kept, used
    context = "\n\n".join(_render_block(i, c) for i, c in enumerate(kept, 1))
    user_msg = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

    try:
        text = _call_llm(SYSTEM_PROMPT, user_msg)
    except Exception as e:
        text = f"[LLM error: {e}]"

    # second safety layer: model itself refuses if context lacks the answer
    if FALLBACK.lower() in text.lower():
        text = FALLBACK
        info["fallback"] = "llm guard: answer not present in context"

    cited = sorted({int(m) for m in re.findall(r"\[(\d{1,2})\]", text)
                    if 1 <= int(m) <= len(kept)})
    srcs = [f"{kept[n-1].meta['doc_title']} - {kept[n-1].meta['section']}" for n in cited]
    info["sources"] = srcs or ([f"{kept[0].meta['doc_title']} - {kept[0].meta['section']}"]
                               if kept else [])
    return (text, info) if return_info else text

#  TESTS / DEMOS 
def banner(title: str):
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)

GOLDEN_SET = [
    # (question, must-contain keywords, answerable?)
    ("How many casual leaves per year?",                        ["12"],      True),
    ("How many days per week can I work from home?",            ["2 days"],  True),
    ("What is the hotel reimbursement limit per night?",        ["150"],     True),
    ("When is salary credited every month?",                    ["28"],      True),
    ("What should I do if I receive a phishing email?",         ["report"],  True),
    ("How long is the probation period for new employees?",     ["90"],      True),
    ("Who won the FIFA World Cup final?",                       None,        False),
    ("How do I bake a chocolate cake at home?",                 None,        False),
    ("What is the capital of Australia?",                       None,        False),
    ("Can I bring my pet dog to the office?",                   None,        False),
]

def demo_fit_context():
    banner("STEP 2 - fit_context() TEST with k = 2, 5, 10 under a token budget")
    q = "Explain the travel and expense reimbursement process."
    for k in (2, 5, 10):
        hits = retrieve(q, k=k)
        kept, used = fit_context(hits, CONTEXT_TOKEN_BUDGET)
        print(f"k={k:>2} | retrieved={len(hits):>2} | kept={len(kept):>2} | "
              f"context_tokens={used}/{CONTEXT_TOKEN_BUDGET} | dropped={len(hits)-len(kept)}")
    print("(chunks are packed in relevance order and stop before exceeding the budget)")

def run_eval():
    banner("STEP 3 - EVALUATION: 6 answerable + 4 unanswerable questions")
    a_ok = a_tot = u_ok = u_tot = 0
    for i, (q, keywords, answerable) in enumerate(GOLDEN_SET, 1):
        text, info = answer(q, k=4, return_info=True)
        if answerable:
            ok = all(kw.lower() in text.lower() for kw in (keywords or []))
            a_tot += 1; a_ok += ok
            verdict = "OK" if ok else f"MISS (expected to contain {keywords})"
        else:
            ok = (text == FALLBACK)
            u_tot += 1; u_ok += ok
            verdict = "OK (correctly refused)" if ok else "LEAK - answered without context!"
        print(f"\n[{i}] Q: {q}")
        print(f"    -> {text}")
        if info["sources"]:
            print(f"    sources: {' | '.join(info['sources'][:3])}")
        print(f"    best_sim={info['best_sim']:.3f} (threshold={SIM_THRESHOLD}) | {verdict}"
              + (f" | {info['fallback']}" if info["fallback"] else ""))
    print(f"\nAnswerable accuracy : {a_ok}/{a_tot}")
    print(f"Refusal accuracy    : {u_ok}/{u_tot}")
    print(f"Overall             : {a_ok + u_ok}/{a_tot + u_tot}")

def chat():
    banner("INTERACTIVE MODE (type 'quit' to exit)")
    try:
        while True:
            q = input("\nQ> ").strip()
            if q.lower() in {"quit", "exit", "q"}:
                break
            if not q:
                continue
            text, info = answer(q, k=4, return_info=True)
            print(f"-> {text}")
            if info["sources"]:
                print(f"   sources: {' | '.join(info['sources'])}")
    except (EOFError, KeyboardInterrupt):
        pass

#  MAIN 
def main():
    created = ensure_docs()
    if created:
        print(f"[setup] wrote {len(created)} sample policy files to {DATA_DIR}/")

    banner("STEP 1 - INDEXING PIPELINE run TWICE (idempotency proof)")
    s1 = build_index()
    print(f"[Run 1] docs={s1['docs']} chunks={s1['chunks']} "
          f"collection_count={s1['collection_count']} ids_hash={s1['ids_hash']}")
    print(f"        sample stable ids: {list(CHUNKS_BY_ID)[:2]}")
    s2 = build_index()
    print(f"[Run 2] docs={s2['docs']} chunks={s2['chunks']} "
          f"collection_count={s2['collection_count']} ids_hash={s2['ids_hash']}")
    idem = s1["ids_hash"] == s2["ids_hash"] and \
           s1["collection_count"] == s2["collection_count"] == s1["chunks"]
    print("IDEMPOTENCY:", "PASS - identical chunk count + stable IDs, no duplicates."
          if idem else "FAIL - inspect chunking/id generation.")

    demo_fit_context()
    run_eval()
    if "--chat" in sys.argv:
        chat()

if __name__ == "__main__":
    main()