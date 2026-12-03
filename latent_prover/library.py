"""Lemma library (discovered_lemmas.lean) and case memory (verified proofs from earlier runs), both BM25.

No Mathlib signature index: on our verified proofs it recalled 6 of the 232 Mathlib names they use (top 10),
because hypothesis names like h₀ h₁ match unrelated lemmas. Two solved analogs from 84 Lean Workbook proofs
contained 24% of the names a miniF2F proof uses (random proofs: 12%)."""
from pathlib import Path
import json
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

HERE = Path(__file__).resolve().parent
DISCOVERED = HERE / 'discovered_lemmas.lean'
# namespace/section/end bookkeeping, or a public theorem/lemma header up to its `:=`.
# shortcut: pattern-matching declarations (`| 0 => ...`, no `:=`) yield a truncated signature; fine for retrieval.
DECL = re.compile(r'^(?:(?:@\[expose\]\s+)?(?:(?:public|noncomputable|meta)\s+)*(namespace|section|mutual|end)\b[ \t]*(\S*)'
                  r'|(?:@\[[^\n]*\]\s*)?(?:(?:public|protected|nonrec)\s+)*(?:theorem|lemma)\s+(\S+)\s(.{0,600}?):=)',
                  re.M | re.S)


def signatures(text):
    """Lean source -> ['theorem Full.Name binders : type', ...] with namespaces resolved."""
    out, stack = [], []
    for m in DECL.finditer(text):
        kind, label, name, sig = m.groups()
        if kind == 'namespace':
            stack.append(label)
        elif kind in ('section', 'mutual'):
            stack.append('')
        elif kind == 'end':
            if stack:
                stack.pop()
        else:
            full = name[len('_root_.'):] if name.startswith('_root_.') else '.'.join([*filter(None, stack), name])
            out.append(f'theorem {full} {" ".join(sig.split())}')
    return out


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        # Lean-aware tokens: identifier pieces split on . and _, numbers, and single math symbols.
        self.vec = CountVectorizer(token_pattern=r'[A-Za-z]+|\d+|[^\sA-Za-z\d(){}\[\],:._]', lowercase=True)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        doc_len = np.asarray(tf.sum(1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((tf.shape[0] - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * doc_len[rows] / max(doc_len.mean(), 1e-9))
        tf.data = tf.data * (k1 + 1) / (tf.data + norm) * idf[tf.indices]
        self.weights = tf.tocsc()

    def top(self, query, k):
        terms = self.vec.transform([query]).indices
        scores = np.asarray(self.weights[:, terms].sum(1)).ravel()
        best = np.argsort(-scores)[:k]
        return [int(i) for i in best if scores[i] > 0]


class CaseMemory:
    """Worked examples for analogical transfer: people solve a new problem by recalling a solved one of the
    same form and reusing its method (Gick & Holyoak 1980). Holds verified proofs from traces JSONL rows
    ({"completion": "```lean4\\ntheorem ... := by ...```"}) and returns those whose statements are closest."""

    def __init__(self, path, max_chars=1500):
        self.decls = {}  # 'binders : type' (whitespace-normalised) -> verified declaration
        for line in Path(path).read_text().splitlines():
            m = re.search(r'```lean4\n(.*?)```', json.loads(line)['completion'], re.S) if line.strip() else None
            key = m and re.match(r'(?:theorem|lemma)\s+\S+\s+(.*?):=\s*by\b', m.group(1), re.S)
            # shortcut: proofs over max_chars are skipped to bound the prompt; truncate them if long proofs matter
            if key and len(m.group(1)) <= max_chars:
                self.decls.setdefault(' '.join(key.group(1).split()), m.group(1).strip())
        self.keys = list(self.decls)
        self.bm25 = BM25(self.keys) if self.keys else None

    def retrieve(self, query, k=2):
        """Up to k proofs of the stored statements most like `query` ('binders : type'), never of query itself."""
        query = ' '.join(query.split())
        hits = self.bm25.top(query, k + 1) if self.bm25 else []
        return [self.decls[self.keys[i]] for i in hits if self.keys[i] != query][:k]


class LemmaLibrary:
    def __init__(self, path=DISCOVERED):
        self.path = Path(path)
        self.path.touch()
        self._docs, self._bm25 = None, None

    def source(self):
        """Verified Lean text of all discovered lemmas (prepended to every Lean check)."""
        return self.path.read_text()

    def retrieve(self, query, k=10):
        if self._bm25 is None:  # rebuilt only after save()
            self._docs = signatures(self.source())
            self._bm25 = BM25(self._docs) if self._docs else None
        return [self._docs[i] for i in self._bm25.top(query, k)] if self._bm25 else []

    def save(self, name, decl):
        """Append a verified declaration unless a lemma with that name is already stored."""
        if re.search(rf'^theorem {re.escape(name)}\s', self.source(), re.M):
            return False
        with self.path.open('a') as f:
            f.write(decl.strip() + '\n\n')
        self._bm25 = None
        return True
