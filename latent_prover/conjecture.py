"""Self-posed theorems: the prover makes up new Lean statements from ones it knows, Lean screens them, and
the survivors go to the graph search (main.prove). Proved conjectures become discovered lemmas, seeds for
later conjectures and training traces, so posing and proving improve together, as in STP (Dong & Ma 2025).

How the parts follow what is known about how people invent new problems:
- Generate, then evaluate. Creative ideas come from the default network proposing freely while the
  executive network checks them (Beaty et al. 2016). Here the model samples statements at high temperature
  and Lean is the strict judge.
- Recombining separate memories. Imagining something new recombines details of separate episodes
  (Schacter & Addis 2007). Each prompt pairs a seed with the least related of a few theorems drawn from
  memory (the seed pool plus every conjecture proved so far).
- Polya's moves for making new problems: generalize, specialize, combine, find an analogue, strengthen.
- Learning progress. People pick tasks whose success rate is changing, not mastered or hopeless ones
  (Ten et al. 2021; Oudeyer). Each move is sampled in proportion to the recent change in how often it
  yields a conjecture the prover then proves; a move with little history counts as promising.
- Novelty. A statement is dropped if it does not elaborate, if `exact?` or a cheap tactic proves it
  (already in Mathlib, or trivial), if `plausible` finds a counterexample, or if it repeats an earlier one.
"Novel" means new to Mathlib and to this run, not important mathematics.
"""
import argparse
import json
import random
import re
import zlib
from pathlib import Path

import main
from latent_model import HybridLatentProver
from library import LemmaLibrary, mathlib_signatures
from main import parse_statement
from search import state_key
from verifier import verify_many

MOVES = {
    'generalize': 'Generalize them: drop or weaken a hypothesis, or replace a constant by a variable.',
    'specialize': 'Specialize them to a sharper special case that is still not obvious.',
    'combine': 'Combine them into one statement whose proof needs ideas from both.',
    'analogize': 'State the analogous result for a different operation, structure or number system.',
    'strengthen': 'Strengthen the conclusion: a sharper bound, an equality, or an extra property.',
}
PROMPT = """Here are two Lean 4 theorems:

```lean4
{a}
```

```lean4
{b}
```

{move} Write one new theorem that you believe is true, that restates neither of them, and that is not \
already in Mathlib. Give only the statement, ending in `:= by sorry`, in one ```lean4 block."""
START = '```lean4\ntheorem '  # reply starts in the Lean block: its prose plan alone overran 384 tokens
EASY = 'first | (simp; done) | omega | (norm_num; done) | linarith | exact?'  # exact?: already in Mathlib


def chat(tok, text):
    if not tok.chat_template:
        return text
    return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)


def parse_conjecture(text):
    """(binders, type) of the first theorem in the last ```lean4 block (or the raw text), or None."""
    blocks = re.findall(r'```lean4?\n(.*?)(?:```|$)', text, re.S)
    m = re.search(r'((?:theorem|lemma)\s+\S+.*?):=\s*(?:by\b|sorry)', blocks[-1] if blocks else text, re.S)
    try:
        _, binders, typ = parse_statement(m.group(1)) if m else (None, None, None)
    except ValueError:
        return None
    return (' '.join(binders.split()), ' '.join(typ.split())) if typ else None


def remote(seed, pool, rng, k=4):
    """Of k random theorems from the pool, the one sharing the fewest words with the seed."""
    words = set(re.findall(r'\w+', seed))
    others = rng.sample([p for p in pool if p != seed], min(k, len(pool) - 1))
    return min(others, key=lambda p: len(words & set(re.findall(r'\w+', p))) / (len(words | set(re.findall(r'\w+', p))) or 1))


class Moves:
    """Learning-progress move selection: weight = |success rate over the last `window` tries minus the
    `window` before| + 0.1; moves with under 2 * window tries get weight 1 (still worth exploring)."""

    def __init__(self, rng, window=4):
        self.rng, self.window, self.history = rng, window, {m: [] for m in MOVES}

    def weight(self, move):
        h, w = self.history[move], self.window
        if len(h) < 2 * w:
            return 1.0
        return abs(sum(h[-w:]) - sum(h[-2 * w:-w])) / w + 0.1

    def pick(self):
        return self.rng.choices(list(MOVES), [self.weight(m) for m in MOVES])[0]

    def record(self, move, success):
        self.history[move].append(float(success))


def screen(cands, opens='', heartbeats=40000):
    """One Lean run for all candidates -> verdict per (binders, type): 'ill-formed', 'trivial', 'refuted'
    or 'open' (worth a proof attempt)."""
    # autoImplicit off: a statement must declare its variables (the model often leaves some free)
    decls = [(f'screen{i}_{kind}', f'set_option maxHeartbeats {heartbeats} in set_option autoImplicit false in\n'
              f'theorem screen{i}_{kind} {b} : {t} := by\n  {tactic}')
             for i, (b, t) in enumerate(cands) for kind, tactic in (('easy', EASY), ('refute', 'plausible'))]
    results = dict(zip([name for name, _ in decls], verify_many(decls, preamble=opens))) if decls else {}

    def statement_error(error):  # span lines: 0 blank, 1 set_option, 2 theorem header, 3 tactic
        m = re.match(r'line (\d+):', error)
        if not m:  # verify_many's own notes; the sorryAx one follows every failed proof
            return error.startswith(('rejected', 'declaration was not elaborated'))
        return int(m.group(1)) <= 2 and 'heartbeats' not in error

    verdicts = []
    for i in range(len(cands)):
        easy, refute = results[f'screen{i}_easy'], results[f'screen{i}_refute']
        if easy.ok:
            verdicts.append('trivial')
        elif any(statement_error(e) for e in easy.errors):
            verdicts.append('ill-formed')
        elif any('Found a counter-example' in e for e in refute.errors):
            verdicts.append('refuted')
        else:
            verdicts.append('open')
    return verdicts


def conjecture_round(prover, pool, seen, library, moves, rng, n=4, opens='', proof_rounds=2, log=print):
    """Pose n conjectures from two remembered theorems with one move, screen them, try to prove the
    survivors. Proved ones join the pool. Returns one record per candidate."""
    seed = rng.choice(pool)
    other, move = remote(seed, pool, rng), moves.pick()
    outs = prover.generate(chat(prover.tok, PROMPT.format(a=seed, b=other, move=MOVES[move])) + START, n=n,
                           max_new_tokens=160, temperature=1.0)
    records, cands = [], []
    for out in outs:
        parsed = parse_conjecture(START + out['clean'])
        # shortcut: exact text match after whitespace normalisation; a renamed variable passes as new
        verdict = 'unparsed' if parsed is None else 'duplicate' if state_key(*parsed) in seen else None
        if parsed:
            seen.add(state_key(*parsed))
        records.append({'move': move, 'seeds': [seed, other], 'statement': parsed and f'{parsed[0]} : {parsed[1]}',
                        'verdict': verdict, 'proof': None})
        if verdict is None:
            cands.append((len(records) - 1, parsed))
    for (i, (binders, typ)), verdict in zip(cands, screen([c for _, c in cands], opens)):
        records[i]['verdict'] = verdict
        if verdict == 'open':
            name = f'conj_{zlib.crc32(state_key(binders, typ).encode()):08x}'
            proof = main.prove(f'theorem {name} {binders} : {typ}', prover, library, rounds=proof_rounds,
                               opens=opens, log=lambda *_: None)
            if proof:
                records[i].update(verdict='proved', proof=proof)
                pool.append(f'theorem {name} {binders} : {typ}')
    for r in records:
        moves.record(move, r['verdict'] == 'proved')
        log(f"{move:10s} {r['verdict']:10s} {r['statement']}")
    return records


def run():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', required=True, help='training task JSONL (rows with task_spec), never the benchmark')
    ap.add_argument('--out', required=True, help='JSONL of every candidate and its verdict (appended)')
    ap.add_argument('--traces', help='where proofs of conjectures go as training traces (default: next to --out)')
    main.model_arguments(ap)
    ap.add_argument('--adapter')
    ap.add_argument('--rounds', type=int, default=20, help='conjecture rounds (n candidates each)')
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--pool', type=int, default=500, help='seed theorems sampled into memory')
    ap.add_argument('--proof-rounds', type=int, default=2)
    ap.add_argument('--entropy-threshold', type=float, help='latent trigger in nats (default: the adapter\'s calibrated value, else 2.2); 1e9 turns it off')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if 'minif2f' in args.seeds.lower():
        ap.error('seeds must be training problems: proofs of conjectures become training data')
    out, rng = Path(args.out), random.Random(args.seed)
    main.TRACES = Path(args.traces or out.with_name(out.stem + '-traces.jsonl'))
    specs = [json.loads(json.loads(line)['task_spec']) for line in open(args.seeds) if line.strip()]
    specs = rng.sample(specs, min(args.pool, len(specs)))
    opens = specs[0].get('opens', '')
    pool = []
    for spec in specs:
        try:
            name, binders, typ = parse_statement(spec['statement'])
        except ValueError:
            continue
        pool.append(f'theorem {name} {" ".join(binders.split())} : {" ".join(typ.split())}')
    seen = {state_key(*parse_statement(p)[1:]) for p in pool}
    prover = HybridLatentProver.from_pretrained(args.model, adapter=args.adapter, loop=args.loop,
                                                entropy_threshold=args.entropy_threshold)
    library, moves, counts = LemmaLibrary(out.with_name(out.stem + '-lemmas.lean'), mathlib_signatures()), Moves(rng), {}
    for rnd in range(args.rounds):
        for r in conjecture_round(prover, pool, seen, library, moves, rng, args.n, opens, args.proof_rounds):
            counts[r['verdict']] = counts.get(r['verdict'], 0) + 1
            with out.open('a') as f:
                f.write(json.dumps({'round': rnd, **r}) + '\n')
    print(json.dumps({'verdicts': counts, 'move_weights': {m: round(moves.weight(m), 2) for m in MOVES}}))


if __name__ == '__main__':
    run()
