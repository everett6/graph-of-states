"""Graph-of-states conjecture-and-proof search.

Each round: pick the open goals with the best novelty/progress score (search.py) -> retrieve discovered
lemmas and two solved analogs (library.CaseMemory, verified proofs of similar statements from earlier runs)
-> sample candidate proofs (`have` subgoal plans) with hybrid latent decoding -> drop candidates whose
subgoals fail a SymPy finite check, and attempts already tried -> verify the rest, and each subgoal as a
standalone lemma, in one Lean run -> save every compiling lemma to discovered_lemmas.lean, add subgoals
and stuck goal states to the graph, and feed each goal's best failure back into its next attempt.
Novelty: later attempts at a goal are told its failed openings and steer their latent thoughts away from
the earlier attempts' thoughts (HybridLatentProver.explore).
"""
import argparse
import json
import re
import sys
import textwrap

import torch

from latent_model import MODEL_ID, HybridLatentProver
from library import HERE, LemmaLibrary
from search import ProofGraph, goal_to_statement
from tools import finite_check, run_sympy
from verifier import verify_many

TRACES = HERE / 'traces.jsonl'  # verified (prompt, completion) pairs for train_bridge.py
PROMPT = """Complete the following Lean 4 code:

```lean4
{statement}
```
{context}{feedback}
Plan the proof as `have` subgoals. To sanity-check a subgoal on small cases (n = 1..5) first, you may write \
<sympy>print(...)</sympy> (Python with SymPy); its output comes back in <result> tags. Finish with the \
complete Lean 4 proof in one ```lean4 block."""
HAVE = re.compile(r'^([ \t]*)have\s*([^\s:]*)\s*:\s*(.+?)\s*:=\s*by\b(.*)$', re.M)
NEXT_COMMAND = re.compile(r'\n(?=(?:theorem|lemma|example|def|end|open|namespace|section|#)\b)')


def parse_statement(statement):
    """'theorem name binders : type [:= by sorry]' -> (name, binders, type)."""
    m = re.match(r'\s*(?:theorem|lemma)\s+(\S+)\s*(.*)', statement, re.S)
    if not m:
        raise ValueError('expected "theorem name binders : type"')
    rest, depth = re.sub(r':=\s*(by)?\s*(sorry)?\s*$', '', m.group(2).strip()).strip(), 0
    for i, ch in enumerate(rest):
        depth += (ch in '([{⦃') - (ch in ')]}⦄')
        if ch == ':' and depth == 0 and rest[i + 1:i + 2] != '=':
            return m.group(1), rest[:i].strip(), rest[i + 1:].strip()
    raise ValueError('no top-level ":" between binders and type')


def decl(name, binders, typ, tactics):
    body = '\n'.join('  ' + line for line in tactics.splitlines()) or '  skip'
    return f'theorem {name} {binders} : {typ} := by\n{body}'


def extract_tactics(completion, name):
    """Tactic block of the target theorem in the model's last ```lean4 block (or raw text)."""
    blocks = re.findall(r'```lean4?\n(.*?)(?:```|$)', completion, re.S)
    code = blocks[-1] if blocks else completion
    header = (re.search(rf'(?:theorem|lemma)\s+{re.escape(name)}\b.*?:=\s*by\b', code, re.S)
              or re.search(r'^(?:theorem|lemma|example)\b.*?:=\s*by\b', code, re.M | re.S))  # never a `have`'s
    body = NEXT_COMMAND.split(code[header.end():] if header else code)[0]
    first, _, rest = body.partition('\n')
    return '\n'.join(filter(None, [first.strip(), textwrap.dedent(rest).strip()]))


def subgoals(tactics):
    """[(name, prop, proof)] for each `have name : prop := by ...` with a one-line prop."""
    lines, out = tactics.splitlines(), []
    for m in HAVE.finditer(tactics):
        indent, rest = len(m.group(1)), []
        for line in lines[tactics[:m.start()].count('\n') + 1:]:
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            rest.append(line)
        proof = '\n'.join(filter(None, [m.group(4).strip(), textwrap.dedent('\n'.join(rest)).strip()]))
        out.append((m.group(2) or 'this', m.group(3), proof))
    return out


def build_prompt(tok, statement, lemmas, feedback, analogs=()):
    """The chat-formatted prompt: statement, solved analogs, lemmas, feedback."""
    def chat(text):
        if not tok.chat_template:
            return text
        return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    context = ''
    if analogs:
        context += '\nVerified proofs of similar theorems; reuse their methods where they fit:\n' + ''.join(
            f'```lean4\n{a}\n```\n' for a in analogs)
    if lemmas:
        context += '\nLemmas that may help:\n' + '\n'.join(lemmas) + '\n'
    return chat(PROMPT.format(statement=statement, context=context, feedback=feedback))


def failure_note(binders, typ, tactics, result):
    errors = '\n'.join(e[:600] for e in result.errors[:3])
    return f'\nA previous attempt:\n```lean4\n{decl("goal", binders, typ, tactics)}\n```\nfailed with Lean errors:\n{errors}\n'


def prove(statement, prover, library, rounds=4, n=4, beam=2, max_new_tokens=1024, log=print, opens='', cases=None):
    """Graph-of-states search (search.ProofGraph). Each round expands up to `beam` open goals with n // beam
    candidates each, verifies every new attempt and `have` subgoal in one Lean run, then grows the graph
    from subgoals and stuck goal states. `opens` (e.g. 'open Real Nat') goes before the statement in the prompt
    and in every Lean check, as benchmark statements expect. `cases` (library.CaseMemory): solved analogs for
    each prompt. Returns the verified root declaration text, or None."""
    name, binders, typ = parse_statement(statement)
    verdict, cex = finite_check(binders, typ)
    if verdict is False:
        log(f'statement is false at {cex}; not attempting a proof')
        return None
    graph = ProofGraph(name, binders, typ)
    # the miniF2F / DeepSeek-Prover header's limit; Lean's default (200000) times out heavier nlinarith calls
    head = 'set_option maxHeartbeats 400000\n' + (opens + '\n\n' if opens else '\n')

    def attempt_prompt(node):
        helpers = [f'theorem Discovered.{c.name} {c.binders} : {c.typ}' for c in node.children if c.proved]
        query = f'{node.binders} : {node.typ}'
        return build_prompt(prover.tok, head + decl(node.name, node.binders, node.typ, 'sorry'),
                            helpers + library.retrieve(query), node.feedback, cases.retrieve(query) if cases else ())

    def mark_proved(node, tactics, prompt=None):
        # Proved by its own attempt: a (prompt, completion) training pair. Proved inside another goal's attempt:
        # hindsight relabelling (Andrychowicz et al. 2017) keeps it under the prompt a direct attempt would get,
        # built before the lemma is saved so the prompt cannot list it, so failed problems still teach their
        # solved subgoals.
        row = {'prompt': prompt or attempt_prompt(node), 'hindsight': prompt is None,
               'completion': f'```lean4\n{decl(node.name, node.binders, node.typ, tactics)}\n```'}
        node.proved, node.lemma = True, decl(f'Discovered.{node.name}', node.binders, node.typ, tactics)
        library.save(f'Discovered.{node.name}', node.lemma)
        with TRACES.open('a') as f:
            f.write(json.dumps(row) + '\n')

    for rnd in range(1, rounds + 1):
        nodes = graph.select(beam)
        if not nodes:
            break
        decls, attempts, notes, outs_all = [], [], {}, []
        for node in nodes:
            node.visits += 1
            prompt = attempt_prompt(node)
            outs = prover.generate(prompt, n=max(1, n // len(nodes)), max_new_tokens=max_new_tokens, tool=run_sympy,
                                   avoid=torch.cat(node.thoughts)[-256:] if node.thoughts else None)
            node.thoughts += [o['thoughts'] for o in outs if len(o['thoughts'])]
            outs_all += outs
            for out in outs:
                tactics = extract_tactics(out['clean'], node.name)
                if not graph.novel(node, tactics):  # already verified at this node
                    continue
                checked = [(p, proof, finite_check(node.binders, p)) for _, p, proof in subgoals(tactics)]
                refuted = [f'subgoal `{p}` is false at {c[1]}' for p, _, c in checked if c[0] is False]
                if refuted:  # a false conjecture means the plan is unsound: skip the Lean run
                    notes.setdefault(node, []).extend(refuted)
                    continue
                label = f'cand{len(attempts)}'
                subs = [(graph.add(graph.child_name(node.binders, p), node.binders, p, parent=node), proof)
                        for p, proof, _ in checked]
                attempts.append((node, label, tactics, subs, prompt))
                decls.append((label, decl(label, node.binders, node.typ, tactics)))
                decls += [(f'{label}_{j}', decl(f'{label}_{j}', node.binders, sub.typ, proof))
                          for j, (sub, proof) in enumerate(subs) if not sub.proved]
        results = dict(zip([d for d, _ in decls], verify_many(decls, preamble=head + library.source()))) if decls else {}
        log(f'round {rnd}: expanded {[(nd.name, nd.depth) for nd in nodes]}, latent episodes '
            f'{[o["latent_episodes"] for o in outs_all]}, latent lengths {[o["latent_lengths"] for o in outs_all]}, '
            f'truncated {sum(o.get("truncated", False) for o in outs_all)}/{len(outs_all)}, '
            f'Lean ok {[lb for _, lb, *_ in attempts if results[lb].ok]}')
        for node, label, tactics, subs, prompt in attempts:  # subgoals first: lemmas even if the proof failed
            for j, (sub, proof) in enumerate(subs):
                res = results.get(f'{label}_{j}')
                if res and res.ok and not sub.proved:  # `have h_main : <the goal>` proves the attempt's own node
                    mark_proved(sub, proof, prompt if sub is node else None)
                elif res and not sub.proved:
                    sub.feedback = failure_note(sub.binders, sub.typ, proof, res)
        failed = {}
        for node, label, tactics, subs, prompt in attempts:
            res = results[label]
            if res.ok and not node.proved:
                mark_proved(node, tactics, prompt)
            elif not res.ok:
                opening = tactics.splitlines()[0][:100] if tactics else ''
                if opening and opening not in node.approaches:
                    node.approaches.append(opening)
                for goal in res.goals:  # where the attempt got stuck: new states to explore
                    restated = goal_to_statement(goal)
                    if restated:
                        graph.add(graph.child_name(*restated), *restated, parent=node)
                if node not in failed or len(res.errors) < len(results[failed[node][0]].errors):
                    failed[node] = (label, tactics)
        for node, (label, tactics) in failed.items():
            node.feedback = (failure_note(node.binders, node.typ, tactics, results[label])
                             + '\nOpenings already tried for this goal, all failed. Start differently:\n'
                             + '\n'.join(f'- `{a}`' for a in node.approaches[-6:]) + '\n')
        for node, refuted in notes.items():
            node.feedback += '\nRefuted by finite checks:\n' + '\n'.join(refuted[:4]) + '\n'
        log(f'  graph {len(graph.nodes)} nodes, {sum(nd.proved for nd in graph.nodes.values())} proved')
        if graph.root.proved:  # by its own attempt, or by a `have` that restates the theorem
            return graph.root.lemma
    return None


def model_arguments(ap):
    """Options shared with train_bridge.py."""
    ap.add_argument('--model', default=MODEL_ID)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('statement', help='e.g. "theorem add_comm_test (a b : Nat) : a + b = b + a"')
    model_arguments(ap)
    ap.add_argument('--adapter', help='train_bridge.py output directory')
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--beam', type=int, default=2, help='goals expanded per round')
    ap.add_argument('--entropy-threshold', type=float, help='latent trigger in nats (default: the adapter\'s calibrated value, else 2.2); 1e9 turns it off')
    ap.add_argument('--latent-noise', type=float, default=0.1, help='latent exploration noise (relative std)')
    args = ap.parse_args()
    prover = HybridLatentProver.from_pretrained(args.model, adapter=args.adapter,
                                                entropy_threshold=args.entropy_threshold,
                                                latent_noise=args.latent_noise)
    proof = prove(args.statement, prover, LemmaLibrary(), rounds=args.rounds, beam=args.beam)
    print(proof or 'no proof found')
    print(f'peak VRAM allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, '
          f'reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB')
    sys.exit(0 if proof else 1)


if __name__ == '__main__':
    main()
