"""Dry-run tests. CPU: a tiny random Llama (near-uniform logits, so entropy ~ ln|V| always triggers).
Lean: compiles add_comm_test against Mathlib. GPU: real 4-bit prover (PROVER_MODEL, default
DeepSeek-Prover-V2-7B; skipped unless already downloaded), VRAM peak and an end-to-end proof."""
import os

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import types  # noqa: E402

import huggingface_hub  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM  # noqa: E402

from ablate import ablate  # noqa: E402
import conjecture  # noqa: E402
import latent_model  # noqa: E402
from latent_model import BOT, EOT, LATENT, HybridLatentProver, load_tokenizer  # noqa: E402
from library import HERE, CaseMemory, LemmaLibrary, signatures  # noqa: E402
import main  # noqa: E402
from search import ProofGraph, goal_to_statement  # noqa: E402
from tools import finite_check, run_sympy  # noqa: E402
from train_bridge import checkpoint_mlps, completion_entropy, encode, latent_loss, train  # noqa: E402
import verifier  # noqa: E402
from verifier import LEAN_PROJECT, LeanResult, LeanServer, verify_many  # noqa: E402

GPU_MODEL = os.environ.get('PROVER_MODEL', latent_model.MODEL_ID)
# any cached tokenizer works for the tiny model; prefer the prover's own
TOKENIZERS = [GPU_MODEL, latent_model.MODEL_ID, 'Goedel-LM/Goedel-Prover-V2-8B', 'Qwen/Qwen2.5-7B']


def tiny_model(tok):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok) + 2, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return LlamaForCausalLM(cfg).eval()


def tiny_prover(tok, model=None, **kw):
    kw = {'latent_steps': 3, 'min_latent_steps': 3, **kw}  # fixed-length episodes unless a test says otherwise
    return HybridLatentProver(model or tiny_model(tok), tok, **kw)


@pytest.fixture(scope='module')
def tiny():
    for name in TOKENIZERS:
        try:
            return tiny_prover(load_tokenizer(name), max_latent_episodes=2)
        except OSError:
            continue
    pytest.skip(f'none of {TOKENIZERS} is cached')


def test_high_entropy_triggers_bot_latent_eot(tiny):
    block = [tiny.bot_id, LATENT, LATENT, LATENT, tiny.eot_id]
    for out in tiny.generate('theorem t : 1 = 1 := by', n=3, max_new_tokens=20, temperature=0):
        ids = out['ids']
        assert ids[:5] == block and ids[6:11] == block  # one discrete token after each <eot>
        assert ids[5] not in (tiny.bot_id, LATENT) and LATENT not in ids[11:]  # episode cap reached
        assert out['latent_episodes'] == 2 and min(out['trigger_entropies']) > 2.2
        assert out['text'].count(BOT) == out['text'].count(EOT) == 2 and BOT not in out['clean']
        assert out['truncated'] == (ids[-1] not in tiny.eos)  # stopped by max_new_tokens, not by EOS
    tiny.entropy_threshold = 1e9
    try:
        assert all(o['latent_episodes'] == 0 for o in tiny.generate('x', n=2, max_new_tokens=10))
    finally:
        tiny.entropy_threshold = 2.2


def test_latent_steps_extend_kv_cache_consistently(tiny):
    """Incremental <bot> + 3 latents + <eot> through the cache == one full pass over the same embeddings."""
    assert tiny.bridge.gate.abs().max() == 0  # hidden-state branch gated off: the latent is a soft token
    ids, cache = tiny.tok('lemma x', return_tensors='pt').input_ids, DynamicCache()
    with torch.no_grad():
        embeds = [tiny.embed(ids)]
        h, _ = tiny.step(embeds[0], cache)
        embeds.append(tiny.embed(torch.tensor([[tiny.bot_id]])))
        h, logits = tiny.step(embeds[-1], cache)
        for _ in range(3):
            embeds.append(tiny.latent(h[:, -1], logits[:, -1])[:, None])
            soft = torch.softmax(tiny.mask(logits[:, -1]), -1) @ tiny.model.get_input_embeddings().weight
            h, logits = tiny.step(embeds[-1], cache)
        embeds.append(tiny.embed(torch.tensor([[tiny.eot_id]])))
        _, incremental = tiny.step(embeds[-1], cache)
        _, full = tiny.step(torch.cat(embeds, 1), DynamicCache())
    assert cache.get_seq_length() == ids.shape[1] + 5
    torch.testing.assert_close(incremental, full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(embeds[-2][:, 0], soft)  # untrained latent = probability-weighted embedding


@pytest.mark.skipif(not shutil.which('bwrap'), reason='bubblewrap not installed')
def test_sympy_tag_runs_mid_generation_in_sandbox(tiny, monkeypatch):
    script = iter(tiny.tok.encode('<sympy>print(2+3)</sympy> ok', add_special_tokens=False)
                  + [tiny.tok.eos_token_id] * 200)
    monkeypatch.setattr(latent_model, 'sample', lambda logits, *_: torch.full((logits.shape[0],), next(script)))
    monkeypatch.setattr(tiny, 'entropy_threshold', 1e9)
    out = tiny.generate('x', n=1, max_new_tokens=60, tool=run_sympy)[0]
    assert '</sympy>\n<result>\n5\n</result>\n' in out['clean']
    assert run_sympy('print(factor(x**2 - 1))') == '(x - 1)*(x + 1)'
    probe = HERE / 'sandbox_probe.txt'
    assert 'Read-only file system' in run_sympy(f'open({str(probe)!r}, "w")') and not probe.exists()


def test_finite_check_filters_false_conjectures():
    assert finite_check('(a b : ℕ)', 'a + b = b + a') == (True, None)
    assert finite_check('(a b : ℕ)', 'a + b = a * b') == (False, {'a': 1, 'b': 1})
    assert finite_check('(a b : ℕ) (h : a > b)', 'a ≥ b + 1') == (True, None)
    assert finite_check('(a b : ℕ) (h : a > b)', 'a > b + 1') == (False, {'a': 2, 'b': 1})
    assert finite_check('(x : ℝ)', 'x / x = 1') == (True, None)
    assert finite_check('(a b : ℕ)', 'a - b + b = a') == (None, None)  # truncated ℕ subtraction
    assert finite_check('(f : ℕ → ℕ) (n : ℕ)', 'f n = n') == (None, None)
    assert finite_check('(x : ℝ)', 'x ^ (1/2) = 1') == (None, None)  # Lean: 1/2 = 0 in the ℕ exponent
    assert finite_check('(x : ℝ)', 'x ^ (1 - 2) = 1') == (None, None)


def test_verify_many_needs_allowed_axioms_and_an_elaborated_declaration(monkeypatch):
    # each decl spans ['', theorem, tactic, #print axioms]: lines 0-3, 4-7, 8-11, 12-15
    monkeypatch.setattr(verifier, 'lean_messages', lambda body, timeout: [
        (3, 'information', "'good' depends on axioms: [propext, Classical.choice, Quot.sound]"),
        (6, 'warning', "declaration uses 'sorry'"), (7, 'information', "'cheat' depends on axioms: [propext, sorryAx]"),
        (15, 'information', "'pure' does not depend on any axioms")])  # 'swallowed' never printed its axioms
    good, cheat, swallowed, pure = verify_many([(n, f'theorem {n} : True := by\n  trivial')
                                                for n in ('good', 'cheat', 'swallowed', 'pure')])
    assert good.ok and pure.ok
    assert not cheat.ok and "uses disallowed axioms: ['sorryAx']" in cheat.errors
    assert not swallowed.ok and 'not elaborated' in swallowed.errors[0]


def test_batched_rows_share_one_prompt_prefill(tiny):
    one = tiny.generate('lemma x', n=1, max_new_tokens=12, temperature=0)[0]
    assert all(o['ids'] == one['ids'] for o in tiny.generate('lemma x', n=3, max_new_tokens=12, temperature=0))


def test_proof_text_cannot_add_commands_that_change_later_checks(monkeypatch):
    monkeypatch.setattr(verifier, 'lean_messages', lambda body, timeout: [])  # nothing may reach Lean
    stmt = 'theorem t (x : ℝ) : x = x := by\n'
    for injected in ('  rfl\n  instance : OfNat ℝ 2 := ⟨3⟩', '  rfl\n  attribute [simp] mul_comm',
                     '  rfl\n  @[simp] theorem two : (2 : ℝ) = 3 := sorry'):
        res, = verify_many([('t', stmt + injected)])
        assert not res.ok and res.errors[0].startswith('rejected')
    assert not verifier.BANNED.search(stmt + '  haveI : Fact (0 < 2) := ⟨by norm_num⟩\n  rfl')


def test_statement_and_proof_parsing():
    assert main.parse_statement('theorem add_comm_test (a b : Nat) : a + b = b + a := by sorry') == (
        'add_comm_test', '(a b : Nat)', 'a + b = b + a')
    completion = ('Plan: commute.\n```lean4\ntheorem add_comm_test (a b : Nat) : a + b = b + a := by\n'
                  '  have h : a + b = b + a := by\n    omega\n  exact h\n```')
    tactics = main.extract_tactics(completion, 'add_comm_test')
    assert tactics == 'have h : a + b = b + a := by\n  omega\nexact h'
    assert main.subgoals(tactics) == [('h', 'a + b = b + a', 'omega')]
    assert main.extract_tactics('have h : 1 = 1 := by rfl\nexact h', 'x') == 'have h : 1 = 1 := by rfl\nexact h'
    plan = 'have h : x = 1 := by\n  norm_num\n\n  linarith\nhave : y = 2 := by simp\nexact h'
    assert main.splice(plan, {0: 'omega'}) == 'have h : x = 1 := by omega\nhave : y = 2 := by simp\nexact h'
    assert main.automation('(n : ℕ) (h₀ : n > 0)') == main.AUTO
    assert main.automation('(x y : ℝ) (h₀ : 0 < x)')[-1] == 'nlinarith [sq_nonneg (x - y), sq_nonneg (x + y)]'


def test_library_retrieval_and_save(tmp_path):
    src = ('namespace Nat\ntheorem add_comm (n m : ℕ) : n + m = m + n := by omega\nend Nat\n'
           '@[simp] theorem mul_one (a : ℕ) : a * 1 = a := by simp\n')
    assert signatures(src) == ['theorem Nat.add_comm (n m : ℕ) : n + m = m + n', 'theorem mul_one (a : ℕ) : a * 1 = a']
    lib = LemmaLibrary(tmp_path / 'discovered.lean')
    assert lib.retrieve('a = a') == []
    assert lib.save('Discovered.t', 'theorem Discovered.t (a : ℕ) : a = a := by rfl')
    assert not lib.save('Discovered.t', 'theorem Discovered.t (a : ℕ) : a = a := by simp')
    assert lib.save('Discovered.c', 'theorem Discovered.c (a b : ℕ) : a + b = b + a := by omega')
    assert lib.retrieve('(a b : ℕ) : b + a = a + b', k=1) == ['theorem Discovered.c (a b : ℕ) : a + b = b + a']
    assert 'theorem Discovered.t (a : ℕ) : a = a' in lib.retrieve('a = a')


def test_case_memory_returns_proofs_of_similar_statements_never_the_query(tmp_path):
    rows = ['theorem amgm (a b : ℝ) (ha : 0 < a) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by\n  nlinarith [sq_nonneg (a - b)]',
            'theorem odd_sq (n : ℕ) (h : n % 2 = 1) : n ^ 2 % 2 = 1 := by\n  simp [Nat.pow_mod, h]',
            'theorem amgm_again (a b : ℝ) (ha : 0 < a) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by\n  nlinarith',  # same statement
            'theorem long (x : ℝ) : x ^ 2 + x ^ 2 ≥ 2 * x * x := by\n' + '  skip\n' * 400]  # over max_chars
    path = tmp_path / 'traces.jsonl'
    path.write_text(''.join(json.dumps({'prompt': 'p', 'completion': f'```lean4\n{r}\n```'}) + '\n' for r in rows))
    cases = CaseMemory(path)
    assert len(cases.decls) == 2  # duplicate statement kept once, overlong proof skipped
    assert cases.retrieve('(x y : ℝ) (hx : 0 < x) : x ^ 2 + y ^ 2 ≥ 2 * x * y', k=1) == [rows[0]]
    assert rows[1] not in cases.retrieve('(n : ℕ) (h : n % 2 = 1) : n ^ 2 % 2 = 1', k=2)  # the query itself


def test_train_step_updates_only_the_added_parts(tiny, tmp_path):
    """One step trains LoRA, the bridge, the hypernetwork and <bot>/<eot>, and nothing else."""
    prover = tiny_prover(tiny.tok)
    rows = [{'prompt': 'Prove: ', 'completion': 'theorem t : 1 = 1 := by rfl'}]
    train(prover, rows, tmp_path / 'ckpt', max_len=64, max_blocks=2, trigger_quantile=0.0, log=lambda *_: None)
    trainable = [n for n, p in prover.named_parameters() if p.requires_grad]
    allowed = ('bridge.', 'hyper.', 'special')
    assert trainable and all('lora_' in n or n.startswith(allowed) for n in trainable)
    assert prover.bridge.gate.abs().sum() > 0 and prover.hyper.head_B[0].weight.abs().sum() > 0  # zero-init outputs learned
    ckpt = tmp_path / 'ckpt'
    assert all((ckpt / f).exists() for f in ('latent.pt', 'adapter_config.json'))
    fresh = tiny_prover(tiny.tok)
    old = {'memory': torch.zeros(8, 64), 'ctx_proj': {}}  # keys of a latent.pt saved before the compressor was removed
    fresh.load_latent_state({**torch.load(ckpt / 'latent.pt'), **old})
    torch.testing.assert_close(fresh.bridge.gate, prover.bridge.gate.detach())
    assert fresh.entropy_threshold == prover.entropy_threshold != 2.2  # calibrated trigger travels with the adapter
    torch.testing.assert_close(fresh.hyper.head_B[0].weight, prover.hyper.head_B[0].weight.detach())



def test_ablate_scores_the_same_tokens_four_ways(tiny):
    rows = [{'prompt': 'Prove: ', 'completion': 'theorem t : 1 = 1 := by rfl'}] * 2
    prover = tiny_prover(tiny.tok, max_latent_episodes=2)
    loss, diffs, with_blocks = ablate(prover, rows, max_len=32, max_blocks=2)
    assert with_blocks == 2 and len(diffs['latent + hypernetwork']) == 2 and all(map(math.isfinite, loss.values()))
    # head_B starts at zero: an untrained hypernetwork writes zero deltas, so it cannot change the loss
    assert loss['latent, no hypernetwork'] == pytest.approx(loss['latent + hypernetwork'])
    # random thoughts at the same positions and step counts (replayed stop decisions) change the loss
    assert loss['latent, random thoughts'] != pytest.approx(loss['latent + hypernetwork'], abs=1e-6)
    assert not {'halted', 'latent'} & set(vars(prover))
    with torch.no_grad():
        prover.hyper.head_B[0].weight.normal_()
    trained, _, _ = ablate(prover, rows, max_len=32, max_blocks=2)
    assert trained['latent + hypernetwork'] != pytest.approx(trained['latent, no hypernetwork'], abs=1e-6)
    assert trained['latent off'] == pytest.approx(loss['latent off'])  # it acts only through latent episodes
    assert 'update' not in vars(prover.hyper)


def test_parse_conjecture_reads_the_statement():
    text = 'Idea:\n```lean4\ntheorem new_one (a b : ℕ) (h : a ≤ b) :\n  a ^ 2 ≤ b ^ 2 := by sorry\n```'
    assert conjecture.parse_conjecture(text) == ('(a b : ℕ) (h : a ≤ b)', 'a ^ 2 ≤ b ^ 2')
    assert conjecture.parse_conjecture('no theorem here') is None


def test_screen_verdicts_from_lean_messages(monkeypatch):
    easy = [LeanResult(True, []), LeanResult(False, ['line 2: unknown identifier']),
            LeanResult(False, ['line 3: linarith failed']), LeanResult(False, ['line 3: exact? could not close', "uses disallowed axioms: ['sorryAx']"]),
            LeanResult(False, ['line 2: (deterministic) timeout, maximum number of heartbeats'])]
    refute = [LeanResult(False, [])] * 2 + [LeanResult(False, ['line 3: Found a counter-example!'])] + [LeanResult(False, [])] * 2

    def fake(decls, preamble=''):
        return [(easy if name.endswith('easy') else refute)[int(name[6:].split('_')[0])] for name, _ in decls]
    monkeypatch.setattr(conjecture, 'verify_many', fake)
    assert conjecture.screen([('', 'True')] * 5) == ['trivial', 'ill-formed', 'refuted', 'open', 'open']


def test_moves_prefer_changing_success_rates():
    moves = conjecture.Moves(random.Random(0), window=2)
    for s in (0, 0, 1, 1):
        moves.record('combine', s)  # rising
    for s in (1, 1, 1, 1):
        moves.record('specialize', s)  # mastered
    assert moves.weight('combine') == pytest.approx(1.1) and moves.weight('specialize') == pytest.approx(0.1)
    assert moves.weight('generalize') == 1.0  # untried: still worth exploring


def test_remote_picks_the_least_related_memory():
    pool = ['theorem a (x : ℝ) : x ^ 2 ≥ 0', 'theorem b (x : ℝ) : x ^ 2 + 1 > 0', 'theorem c (n : ℕ) : n ∣ n * 3']
    assert conjecture.remote(pool[0], pool, random.Random(0), k=2) == pool[2]


def test_conjecture_round_screens_proves_and_remembers(monkeypatch):
    class FakeProver:
        tok = types.SimpleNamespace(chat_template=None)

        def generate(self, prompt, n, **kw):
            assert 'theorem s1' in prompt and 'theorem s2' in prompt and prompt.endswith(conjecture.START)
            return [{'clean': f'c (n : ℕ) : n + {k} ≥ {k} := by sorry\n```'} for k in (1, 1, 2)] + [{'clean': 'nonsense'}]
    monkeypatch.setattr(conjecture, 'screen', lambda cands, opens: ['open', 'trivial'][:len(cands)])
    monkeypatch.setattr(conjecture.main, 'prove', lambda statement, *a, **kw: f'{statement} := by omega')
    pool, seen, moves = ['theorem s1 (x : ℕ) : x ≤ x + 1', 'theorem s2 (y : ℤ) : y * y ≥ 0'], set(), conjecture.Moves(random.Random(0))
    records = conjecture.conjecture_round(FakeProver(), pool, seen, None, moves, random.Random(0), log=lambda *_: None)
    assert [r['verdict'] for r in records] == ['proved', 'duplicate', 'trivial', 'unparsed']
    assert pool[-1].startswith('theorem conj_') and len(pool) == 3 and len(seen) == 2
    assert sum(map(len, moves.history.values())) == 4


@pytest.mark.skipif(not (LEAN_PROJECT / 'lake-manifest.json').exists(), reason='no Lean project')
def test_lean_screen_on_mathlib():
    """Real Lean: trivial, ill-formed, false (plausible finds n = 2), open, and one with an undeclared variable."""
    cands = [('(n : ℕ)', 'n + 0 = n'), ('(n : ℕ)', 'n + = 2'), ('(n : ℕ) (h : 2 ≤ n)', 'n ^ 2 < 2 ^ n'),
             ('(n : ℕ) (h : 5 ≤ n)', 'n ^ 2 < 2 ^ n'), ('(d : ℕ)', 'd ∣ x * d + 1 → d = 1')]
    assert conjecture.screen(cands, 'open BigOperators Real Nat Topology Rat') == [
        'trivial', 'ill-formed', 'refuted', 'open', 'ill-formed']  # last: x is never declared

def latent_blocks(ids, prover):
    """Lengths of every <bot> L..L <eot> block in an id list."""
    blocks, k = [], None
    for t in ids:
        if t == prover.bot_id:
            k = 0
        elif t == LATENT:
            k += 1
        elif t == prover.eot_id:
            blocks.append(k)
            k = None
    return blocks


def test_latent_length_adapts_between_bounds(tiny):
    prover = tiny_prover(tiny.tok, latent_steps=5, min_latent_steps=1, max_latent_episodes=3,
                         halt_motion=1e9, halt_entropy=1e9)  # always "converged": stop at the minimum
    out = prover.generate('x', n=2, max_new_tokens=30, temperature=0)
    assert all(latent_blocks(o['ids'], prover) == o['latent_lengths'] == [1, 1, 1] for o in out)
    prover.halt_motion = 0.0  # never converged: run to the maximum
    out = prover.generate('x', n=2, max_new_tokens=30, temperature=0)
    assert all(latent_blocks(o['ids'], prover) == o['latent_lengths'] == [5, 5, 5] for o in out)


def test_latent_noise_gives_each_candidate_its_own_trajectory(tiny, monkeypatch):
    fed, real_step = [], tiny.step
    monkeypatch.setattr(tiny, 'step', lambda e, cache, all_logits=False: fed.append(e.clone()) or real_step(e, cache, all_logits))
    for noise in (0.0, 0.5):
        fed.clear()
        monkeypatch.setattr(tiny, 'latent_noise', noise)
        tiny.generate('x', n=2, max_new_tokens=3, temperature=0)  # steps: prompt, <bot>, first latent
        assert torch.equal(fed[2][0], fed[2][1]) == (noise == 0.0)


def test_hypernetwork_starts_as_base_model_and_rewrites_each_rows_weights(tiny):
    """Generated weights reach the model only through the zero-initialised B head; a row's thought rewrites
    that row's weights alone; generation starts and ends on the base weights and thinking changes its output."""
    prover = tiny_prover(tiny.tok)
    ids = torch.tensor([[5, 6, 7]] * 2)

    def logits():
        return prover.step(prover.embed(ids), DynamicCache())[1]

    with torch.no_grad():
        base = logits()
        prover.hyper.update(torch.randn(2, 64))
        assert prover.hyper.weights[0][0].abs().sum() > 0  # A is generated from the thought
        torch.testing.assert_close(logits(), base)  # B head = 0: still the base model
        for head in prover.hyper.head_B:
            torch.nn.init.normal_(head.weight)
        prover.hyper.reset(2)
        prover.hyper.update(torch.randn(1, 64), [1])  # only row 1 thinks
        moved = logits()
    torch.testing.assert_close(moved[0], base[0])
    assert not torch.allclose(moved[1], base[1])
    rewritten = prover.generate('x', n=1, max_new_tokens=12, temperature=0)[0]
    assert prover.hyper.weights is None and rewritten['latent_episodes'] == 2
    for head in prover.hyper.head_B:
        torch.nn.init.zeros_(head.weight)
    assert prover.generate('x', n=1, max_new_tokens=12, temperature=0)[0]['ids'] != rewritten['ids']


def crowding(thoughts, avoid):
    """Mean similarity of each thought to its 4 nearest earlier thoughts, after removing their mean."""
    unit, centre = torch.nn.functional.normalize, avoid.mean(0)
    return (unit(thoughts - centre, dim=-1) @ unit(avoid - centre, dim=-1).T).topk(4, -1).values.mean().item()


def test_novelty_search_steers_latents_away_from_earlier_thoughts(tiny, monkeypatch):
    monkeypatch.setattr(tiny, 'latent_noise', 0.1)
    torch.manual_seed(0)
    z = 4 * torch.ones(128, 64) + torch.randn(128, 64)  # one dominant direction: raw cosine ~0.94, as on DeepSeek
    avoid = z + 0.3 * torch.randn_like(z)  # earlier thoughts close to the current ones
    assert crowding(tiny.explore(z, avoid), avoid) < crowding(tiny.explore(z), avoid) - 0.03  # 0.446 -> 0.404
    for out in tiny.generate('x', n=2, max_new_tokens=12, avoid=torch.randn(5, 64)):
        assert out['thoughts'].shape == (out['ids'].count(LATENT), 64)


def test_goal_states_become_statements():
    assert goal_to_statement('a b : ℕ\nh : a < b\n⊢ a + 1 ≤ b') == ('(a b : ℕ) (h : a < b)', 'a + 1 ≤ b')
    assert goal_to_statement('case succ\nn : ℕ\nih✝ : n = n\n⊢ n + 1 = n + 1') == (
        '(n : ℕ) (ih_x : n = n)', 'n + 1 = n + 1')
    assert goal_to_statement('α : Type\ninst✝¹ : Group α\nx : α\n⊢ x * 1 = x') == (
        '(α : Type) [Group α] (x : α)', 'x * 1 = x')
    assert goal_to_statement('h : a +\n    b = c\n⊢ c = a + b') == ('(h : a + b = c)', 'c = a + b')
    assert goal_to_statement('⊢ ?m.5 = 1') is None and goal_to_statement('x : ℕ := 3\n⊢ x = 3') is None


def test_graph_prefers_novel_states_and_revisits_parents():
    graph = ProofGraph('t', '(a : ℕ)', 'a = a')
    graph.root.visits = 1
    child = graph.add('t_1', '(a : ℕ)', 'a + 0 = a', parent=graph.root)
    other = graph.add('t_2', '(a : ℕ)', 'a * 1 = a', parent=graph.root)
    assert graph.select(1) == [child] and graph.add('x', '(a :  ℕ)', 'a * 1  = a', parent=child) is other
    assert other.reached == 2 and graph.select(1) == [child]  # reached twice: less novel
    child.proved = True
    assert graph.select(1) == [graph.root]  # half its children proved: worth another attempt
    assert graph.novel(graph.root, 'simp') and not graph.novel(graph.root, ' simp ')


def test_graph_search_proves_through_a_stuck_state(tiny, tmp_path, monkeypatch):
    """Round 1 gets stuck at `b + a = a + b`; round 2 proves that state (the repeated root attempt is not
    re-verified); round 3 proves the root with the new lemma."""
    monkeypatch.setattr(main, 'TRACES', tmp_path / 'traces.jsonl')
    monkeypatch.setattr(main, 'AUTO', ())  # these fakes would accept automation's `omega`
    calls, prompts = [], []

    def generate(prompt, n=1, **_):
        name = prompt.split('theorem ', 1)[1].split()[0]
        prompts.append(prompt)
        helper = next((w for w in prompt.split() if w.startswith('Discovered.')), None)
        tactics = 'omega' if name != 'add_comm_test' else f'exact ({helper} a b).symm' if helper else 'exact foo'
        calls.append(name)
        return [{'clean': tactics, 'latent_episodes': 0, 'latent_lengths': [], 'thoughts': torch.zeros(0, 64)}] * n

    def verify(decls, preamble=''):
        assert preamble.startswith('set_option maxHeartbeats 400000\nopen Nat\n')  # benchmark header
        return [LeanResult(True) if 'omega' in t or 'Discovered.' in t else
                LeanResult(False, ['line 1: unknown identifier foo'], ['a b : ℕ\n⊢ b + a = a + b']) for _, t in decls]

    monkeypatch.setattr(tiny, 'generate', generate)
    monkeypatch.setattr(main, 'verify_many', verify)
    library = LemmaLibrary(tmp_path / 'discovered.lean')
    log = []
    proof = main.prove('theorem add_comm_test (a b : ℕ) : a + b = b + a', tiny, library, rounds=4, log=log.append,
                       opens='open Nat')
    child = 'add_comm_test_' + calls[1].split('_')[-1]
    assert all('open Nat\n\ntheorem' in p for p in prompts)
    assert calls == ['add_comm_test', child, 'add_comm_test', 'add_comm_test']
    assert 'Openings already tried' in prompts[2] and '- `exact foo`' in prompts[2]  # round 2 is told what failed
    assert proof == f'theorem Discovered.add_comm_test (a b : ℕ) : a + b = b + a := by\n  exact (Discovered.{child} a b).symm'
    assert f'Discovered.{child}' in library.source()
    traces = [json.loads(line) for line in (tmp_path / 'traces.jsonl').read_text().splitlines()]
    assert len(traces) == 2 and all(set(t) == {'prompt', 'completion', 'hindsight'} for t in traces)
    assert not any(t['hindsight'] for t in traces)  # both proved by their own attempts


def test_graph_search_returns_root_proved_by_its_own_subgoal(tiny, tmp_path, monkeypatch):
    """`have h : <the theorem> := by omega; exact h`: the subgoal *is* the root node."""
    monkeypatch.setattr(main, 'TRACES', tmp_path / 'traces.jsonl')
    monkeypatch.setattr(main, 'AUTO', ())
    monkeypatch.setattr(tiny, 'generate', lambda prompt, n=1, **_: [
        {'clean': 'have h : a + b = b + a := by omega\nexact (h : a = a)', 'latent_episodes': 0, 'latent_lengths': [],
         'thoughts': torch.zeros(0, 64)}] * n)
    monkeypatch.setattr(main, 'verify_many', lambda decls, preamble='': [
        LeanResult('exact' not in t, [] if 'exact' not in t else ['line 2: type mismatch']) for _, t in decls])
    library = LemmaLibrary(tmp_path / 'discovered.lean')
    proof = main.prove('theorem add_comm_test (a b : ℕ) : a + b = b + a', tiny, library, rounds=2, log=lambda *_: None)
    assert proof == 'theorem Discovered.add_comm_test (a b : ℕ) : a + b = b + a := by\n  omega'
    traces = [json.loads(line) for line in (tmp_path / 'traces.jsonl').read_text().splitlines()]
    assert [t['completion'] for t in traces] == ['```lean4\ntheorem add_comm_test (a b : ℕ) : a + b = b + a := by\n  omega\n```']


def test_failed_attempt_keeps_its_solved_subgoal_as_a_hindsight_trace(tiny, tmp_path, monkeypatch):
    """The root attempt fails but its `have` compiles: the subgoal becomes a trace under the prompt a direct attempt
    at it would get (with solved analogs, without itself as a lemma). Every prompt shows the analogs."""
    monkeypatch.setattr(main, 'TRACES', tmp_path / 'traces.jsonl')
    monkeypatch.setattr(main, 'AUTO', ())
    analog = 'theorem zero_add_r (x : ℕ) : x + 0 = x := by\n  omega'
    memory = tmp_path / 'memory.jsonl'
    memory.write_text(json.dumps({'completion': f'```lean4\n{analog}\n```'}) + '\n')
    prompts = []

    def generate(prompt, n=1, **_):
        prompts.append(prompt)
        return [{'clean': 'have h1 : a + 0 = a := by omega\nexact foo', 'latent_episodes': 0, 'latent_lengths': [],
                 'thoughts': torch.zeros(0, 64)}] * n
    monkeypatch.setattr(tiny, 'generate', generate)
    monkeypatch.setattr(main, 'verify_many', lambda decls, preamble='': [
        LeanResult('foo' not in t, [] if 'foo' not in t else ['line 2: unknown identifier foo']) for _, t in decls])
    library = LemmaLibrary(tmp_path / 'discovered.lean')
    assert main.prove('theorem hs (a b : ℕ) : a + b = b + a', tiny, library, rounds=1, log=lambda *_: None,
                      cases=CaseMemory(memory)) is None
    assert 'Verified proofs of similar theorems' in prompts[0] and analog in prompts[0]
    [trace] = [json.loads(line) for line in (tmp_path / 'traces.jsonl').read_text().splitlines()]
    sub = trace['completion'].split('theorem ')[1].split()[0]
    assert trace['hindsight'] and f'theorem {sub} (a b : ℕ) : a + 0 = a := by\n  sorry' in trace['prompt']
    assert f'Discovered.{sub}' not in trace['prompt'] and analog in trace['prompt']
    assert trace['completion'] == f'```lean4\ntheorem {sub} (a b : ℕ) : a + 0 = a := by\n  omega\n```'
    assert f'Discovered.{sub}' in library.source()


def test_automation_closes_a_failed_have_and_the_repaired_attempt_proves_the_root(tiny, tmp_path, monkeypatch):
    """The model's plan is right but its `have` tactic fails. Automation proves the subgoal (no trace: not the
    model's proof), and the attempt checked again with the `have` closed by that lemma proves the root."""
    monkeypatch.setattr(main, 'TRACES', tmp_path / 'traces.jsonl')
    monkeypatch.setattr(tiny, 'generate', lambda prompt, n=1, **_: [
        {'clean': 'have h1 : b + a = a + b := by bad_tactic\nexact h1.symm', 'latent_episodes': 0,
         'latent_lengths': [], 'thoughts': torch.zeros(0, 64)}] * n)
    calls = []

    def verify(decls, preamble=''):
        calls.append(decls)

        def ok(name, text):  # automation closes only the subgoal, and only with omega
            if name.startswith('auto'):
                return ': b + a = a + b := by' in text and text.endswith('\n  omega')
            return 'bad_tactic' not in text
        return [LeanResult(ok(n, t), [] if ok(n, t) else ['line 1: failed']) for n, t in decls]

    monkeypatch.setattr(main, 'verify_many', verify)
    library = LemmaLibrary(tmp_path / 'discovered.lean')
    proof = main.prove('theorem rp (a b : ℕ) : a + b = b + a', tiny, library, rounds=2, log=lambda *_: None)
    auto = [t.rsplit('\n  ', 1)[1] for n, t in calls[0] if n.startswith('auto')]
    assert len(auto) == 2 * len(main.AUTO) and set(auto) == set(main.AUTO)  # root and subgoal, one tactic each
    sub = library.source().split('theorem Discovered.')[1].split()[0]
    assert f'theorem Discovered.{sub} (a b : ℕ) : b + a = a + b := by\n  omega' in library.source()
    assert proof == ('theorem Discovered.rp (a b : ℕ) : a + b = b + a := by\n'
                     f'  have h1 : b + a = a + b := by apply Discovered.{sub} <;> assumption\n  exact h1.symm')
    [trace] = [json.loads(line) for line in (tmp_path / 'traces.jsonl').read_text().splitlines()]
    assert f'theorem Discovered.{sub} (a b : ℕ) : b + a = a + b' in trace['prompt']  # the lemma it applies
    assert f'apply Discovered.{sub}' in trace['completion'] and len(calls) == 2  # solved in round 1


def test_chunked_latent_loss_and_checkpoint_mlps_match_exact_reference(tiny):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(tiny_model(tiny.tok), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'v_proj', 'gate_proj']))
    prover = tiny_prover(tiny.tok, model, max_latent_episodes=2)
    with torch.no_grad():
        prover.bridge.gate.fill_(0.1)
        prover.hyper.head_B[0].weight.normal_(std=0.05)
    row = {'prompt': 'Prove: ', 'completion': 'theorem t (n : Nat) : n + 0 = n := by omega'}
    embeds, comp = encode(prover, row, max_len=64)
    assert comp.shape[1] >= 10
    cuts = [3, 7]
    torch.testing.assert_close(completion_entropy(prover, embeds, comp, chunk=4),
                               completion_entropy(prover, embeds, comp, chunk=1024))

    prover.train()
    prover.hyper.reset()
    prover.zero_grad(set_to_none=True)
    cache, ref_total, n = DynamicCache(), 0.0, comp.shape[1]
    with torch.set_grad_enabled(embeds.requires_grad):
        _, pending = prover.step(embeds, cache)
    for start, end in zip([0, *cuts, n], [*cuts, n]):
        if start:
            bot, eot = (torch.tensor([[t]]) for t in (prover.bot_id, prover.eot_id))
            h, logits = prover.step(prover.embed(bot), cache)
            h, logits = h[:, -1], logits[:, -1]
            ent = prover.entropy(prover.mask(logits.detach()))
            for k in range(1, prover.latent_steps + 1):
                if k > 1 and (k - 1) % 2 == 0:
                    h, logits = h.detach(), logits.detach()
                prev_h, prev_ent = h, ent
                prover.hyper.update(h)
                h, logits = prover.step(prover.latent(h, logits)[:, None], cache)
                h, logits = h[:, -1], logits[:, -1]
                ent = prover.entropy(prover.mask(logits.detach()))
                if prover.halted(k, prover.motion(h.detach(), prev_h.detach()).item(), abs(ent - prev_ent).item()):
                    break
            pending = prover.step(prover.embed(eot), cache)[1]
        _, logits = prover.step(prover.embed(comp[:, start:end]), cache, all_logits=True)
        pred = torch.cat([pending, logits[:, :-1]], 1)
        loss = torch.nn.functional.cross_entropy(pred[0].float(), comp[0, start:end], reduction='sum') / n
        (loss * 0.5).backward()
        ref_total += loss.item()
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
        if prover.hyper.weights is not None:
            prover.hyper.weights = [(A.detach(), B.detach()) for A, B in prover.hyper.weights]

    lora_name = next(name for name, p in prover.named_parameters()
                     if p.requires_grad and 'gate_proj' in name and 'lora_B' in name)
    watched = {'bridge.gate': prover.bridge.gate, 'hyper.B0': prover.hyper.head_B[0].weight,
               'special': prover.special, lora_name: dict(prover.named_parameters())[lora_name]}
    ref_grads = {name: p.grad.detach().clone() for name, p in watched.items()}

    orig_mlps = [layer.mlp for layer in prover.model.get_decoder().layers]
    prover.hyper.reset()
    prover.zero_grad(set_to_none=True)
    with checkpoint_mlps(prover.model):
        got_total = latent_loss(prover, embeds, comp, cuts, backward=True, scale=0.5, chunk=4)
    assert [layer.mlp for layer in prover.model.get_decoder().layers] == orig_mlps
    assert got_total == pytest.approx(ref_total, abs=1e-5)
    for name, p in watched.items():
        assert p.grad is not None and p.grad.abs().sum() > 0
        torch.testing.assert_close(p.grad, ref_grads[name], atol=1e-4, rtol=1e-4)


def test_train_grad_accum_and_peft_ablate_roundtrip(tiny, tmp_path):
    from peft import PeftModel
    prover = tiny_prover(tiny.tok, tiny_model(tiny.tok))
    rows = [{'prompt': 'Prove: ', 'completion': f'theorem t{i} : 1 = 1 := by rfl'} for i in range(3)]
    logs = []
    train(prover, rows, tmp_path / 'ckpt', epochs=2, grad_accum=2, max_len=64, max_blocks=2,
          trigger_quantile=0.0, log=logs.append)
    assert len(logs) == 7 and prover.hyper.weights is None and not prover.training
    assert prover.bridge.gate.abs().sum() > 0 and prover.hyper.head_B[0].weight.abs().sum() > 0
    assert any('lora_' in n and p.abs().sum() > 0 for n, p in prover.named_parameters() if p.requires_grad)

    fresh = tiny_prover(tiny.tok, tiny_model(tiny.tok))
    fresh.model = PeftModel.from_pretrained(fresh.model, tmp_path / 'ckpt').eval()
    fresh.load_latent_state(torch.load(tmp_path / 'ckpt' / 'latent.pt'))
    loss, diffs, with_blocks = ablate(fresh, rows[:2], max_len=64, max_blocks=2)
    assert with_blocks > 0 and len(diffs['latent + hypernetwork']) == 2
    assert all(math.isfinite(v) for v in loss.values())


@pytest.mark.skipif(not (LEAN_PROJECT / 'lake-manifest.json').exists(), reason='no Lean project')
def test_lean_verifies_add_comm_test():
    stmt = '(a b : Nat) : a + b = b + a'
    good, wrong, cheat = verify_many([('add_comm_test', f'theorem add_comm_test {stmt} := by\n  omega'),
                                      ('wrong', f'theorem wrong {stmt} := by\n  rfl'),
                                      ('cheat', f'theorem cheat {stmt} := by\n  sorry')])
    assert good.ok and not good.errors
    assert not wrong.ok and '⊢ a + b = b + a' in wrong.goals[0]
    assert not cheat.ok
    assert verifier.SERVER['off'] or verifier.SERVER['server'] is not None  # the persistent server answered


@pytest.mark.skipif(not (LEAN_PROJECT / 'lake-manifest.json').exists(), reason='no Lean project')
def test_lean_server_maps_body_lines_and_refuses_a_broken_header():
    server = LeanServer(header='')
    first = server.check('theorem t : 2 + 2 = 4 := by\n  rfl\n#print axioms t\n', 60)
    second = server.check('theorem t : 2 + 2 = 5 := by\n  rfl\n#print axioms t\n', 60)  # the edit is seen
    assert [(line, sev) for line, sev, _ in first] == [(2, 'information')] and 'axioms' in first[0][2]
    assert (1, 'error') in [(line, sev) for line, sev, _ in second]  # at the failing `rfl`
    with pytest.raises(RuntimeError, match='header failed'):  # would reject every proof: fall back instead
        LeanServer(header='import NoSuchModule\n').check('', 60)


def downloaded(name):
    return os.path.isdir(name) or isinstance(huggingface_hub.try_to_load_from_cache(name, 'config.json'), str)


@pytest.mark.skipif(not torch.cuda.is_available() or not downloaded(GPU_MODEL), reason=f'needs CUDA and {GPU_MODEL}')
def test_gpu_vram_and_end_to_end_proof(tmp_path, monkeypatch):
    """Everything on: hypernetwork, latent noise with novelty search, adaptive latent length, graph search."""
    monkeypatch.setattr(main, 'TRACES', tmp_path / 'traces.jsonl')
    prover = HybridLatentProver.from_pretrained(GPU_MODEL, latent_noise=0.1)
    torch.cuda.reset_peak_memory_stats()
    prover.entropy_threshold = 0.0  # force the latent loop on the real model
    forced = prover.generate('theorem t (n : Nat) : n + 0 = n := by', n=4, max_new_tokens=32)
    assert all(o['latent_episodes'] > 0 for o in forced)
    avoid = torch.cat([o['thoughts'] for o in forced])  # novelty search: the next attempt avoids these thoughts
    torch.manual_seed(1)
    plain = prover.generate('theorem t (n : Nat) : n + 0 = n := by', n=4, max_new_tokens=32)
    torch.manual_seed(1)
    novel = prover.generate('theorem t (n : Nat) : n + 0 = n := by', n=4, max_new_tokens=32, avoid=avoid)
    plain, novel = (crowding(torch.cat([o['thoughts'] for o in outs]), avoid) for outs in (plain, novel))
    prover.entropy_threshold = 2.2
    library = LemmaLibrary(tmp_path / 'discovered.lean')
    statement = 'theorem add_comm_test (a b : Nat) : a + b = b + a'
    log = []
    proof = main.prove(statement, prover, library, rounds=3, log=log.append)
    peak_alloc, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    print(f'\n{GPU_MODEL}: forced latent lengths {[o["latent_lengths"] for o in forced]}; similarity to earlier '
          f'thoughts {plain:.4f} plain vs {novel:.4f} with novelty search\n' + '\n'.join(log) + f'\nproof:\n{proof}\n'
          f'peak VRAM allocated {peak_alloc / 1e9:.2f} GB, reserved {peak_reserved / 1e9:.2f} GB')
    assert proof is not None and novel < plain
    assert peak_reserved < 10e9


def test_early_stop_only_when_the_full_sign_test_verdict_is_fixed():
    from evaluate import settled, sign_p, verdict
    assert sign_p(0, 0) == 1.0 and abs(sign_p(0, 6) - 2 / 64) < 1e-12
    assert verdict(0, 6, 0.05) == 'worse' and verdict(3, 3, 0.05) == 'no difference'
    assert settled(0, 6, 0, 0, 0.05) == 'worse'
    assert settled(0, 6, 1, 0, 0.05) is None  # one more win would make it 1/6, p = 0.125
    assert settled(0, 6, 0, 5, 0.05) == 'worse'  # problems the other arm proved can only add losses
    assert settled(0, 20, 3, 3, 0.05) == 'worse'
    assert settled(5, 5, 1, 1, 0.05) == 'no difference'
    assert settled(5, 5, 10, 10, 0.05) is None  # 15 wins to 5: p = 0.041


def test_latent_only_drops_rows_below_the_trigger(tiny, tmp_path):
    rows = [{'prompt': 'Prove: ', 'completion': 'theorem t : 1 = 1 := by rfl'}]
    logs = []
    train(tiny_prover(tiny.tok), rows, tmp_path / 'a', max_len=64, trigger_quantile=0.0, latent_only=True,
          log=logs.append)
    assert 'latent-only: kept 1 of 1 rows with a token above the trigger' in logs
    with pytest.raises(ValueError, match='latent trigger'):  # quantile 1.0 = the max: no token is strictly above
        train(tiny_prover(tiny.tok), rows, tmp_path / 'b', max_len=64, trigger_quantile=1.0, latent_only=True,
              log=lambda *_: None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_triton_nf4_matches_bitsandbytes_dequantized_weights():
    import bitsandbytes as bnb
    from triton_nf4 import nf4_matmul, supported
    torch.manual_seed(0)
    lin = bnb.nn.Linear4bit(1024, 384, bias=False, compute_dtype=torch.bfloat16, quant_type='nf4',
                            compress_statistics=True)
    lin.weight = bnb.nn.Params4bit(torch.randn(384, 1024) * 0.02, requires_grad=False, quant_type='nf4',
                                   compress_statistics=True)
    lin = lin.cuda()
    ref_w = bnb.functional.dequantize_4bit(lin.weight.data, lin.weight.quant_state).float()
    for rows in (1, 3, 8, 16):
        x = torch.randn(rows, 1024, device='cuda', dtype=torch.bfloat16)
        with torch.no_grad():
            assert supported(x, lin.weight) == (rows >= 8)  # dispatch only where it beats bitsandbytes
            ref = x.float() @ ref_w.T
            assert (nf4_matmul(x, lin.weight).float() - ref).abs().max() < 1e-2 * ref.abs().max()
    assert not supported(torch.randn(17, 1024, device='cuda'), lin.weight)  # prefill stays on bitsandbytes
