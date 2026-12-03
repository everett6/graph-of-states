"""Lemma library: Mathlib theorem signatures + discovered_lemmas.lean, retrieved with BM25."""
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from verifier import LEAN_PROJECT

HERE = Path(__file__).resolve().parent
DISCOVERED = HERE / 'discovered_lemmas.lean'
INDEX = HERE / 'mathlib_signatures.txt'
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


def mathlib_signatures(index=INDEX, root=LEAN_PROJECT / '.lake' / 'packages' / 'mathlib' / 'Mathlib'):
    """Parse every Mathlib file once and cache the signatures, one per line."""
    if not index.exists():
        sigs = [s for f in sorted(Path(root).rglob('*.lean')) for s in signatures(f.read_text(errors='ignore'))]
        index.write_text('\n'.join(sigs) + '\n')
    return index.read_text().splitlines()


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


class LemmaLibrary:
    def __init__(self, path=DISCOVERED, mathlib=None):
        """`mathlib`: list of signatures (default: the parsed Mathlib index)."""
        self.path = Path(path)
        self.path.touch()
        self.mathlib = mathlib_signatures() if mathlib is None else mathlib
        self._docs, self._bm25 = None, None

    def source(self):
        """Verified Lean text of all discovered lemmas (prepended to every Lean check)."""
        return self.path.read_text()

    def retrieve(self, query, k=10):
        if self._bm25 is None:  # rebuilt only after save(); Mathlib alone takes a few seconds
            self._docs = signatures(self.source()) + self.mathlib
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
