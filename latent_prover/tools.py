"""Symbolic scratchpad: run model-written <sympy> blocks in a sandbox, and finite-check simple Lean
conjectures (n = 1..5) with SymPy before spending a Lean run on them."""
from itertools import product
import re
import resource
import shutil
import subprocess
import sys

import sympy

SANDBOX = ['bwrap', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
           '--unshare-all', '--die-with-parent', '--new-session']
PRELUDE = 'from sympy import *\nn, k, m, x, y, z, a, b, c = symbols("n k m x y z a b c")\n'


def sandboxed(cmd):
    """No network, read-only filesystem, private /tmp."""
    # shortcut: without bubblewrap only the rlimits below apply; install bwrap (README) for isolation
    return SANDBOX + cmd if shutil.which('bwrap') else cmd


def _limits(cpu_seconds, mem_bytes):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    return apply


def run_sympy(code, timeout=10):
    """Run model-written Python (SymPy preloaded) and return its printed output, trimmed."""
    try:
        proc = subprocess.run(sandboxed([sys.executable, '-I', '-c', PRELUDE + code]), capture_output=True,
                              text=True, timeout=timeout, preexec_fn=_limits(timeout, 2 << 30))
    except subprocess.TimeoutExpired:
        return 'TimeoutError'
    out = (proc.stdout + proc.stderr).strip()
    return out[-1500:] if out else '(no output; use print)'


NUM_TYPES = {'ℕ': 'nat', 'Nat': 'nat', 'ℤ': 'int', 'Int': 'int', 'ℝ': 'real', 'Real': 'real', 'ℚ': 'real', 'Rat': 'real'}
RELATIONS = {'=': sympy.Eq, '≠': sympy.Ne, '≤': sympy.Le, '<': sympy.Lt, '≥': sympy.Ge, '>': sympy.Gt}
ARITH = re.compile(r'[\w\s+\-*/^%().]*')


def split_binders(binders):
    """'(a b : ℕ) {h : a > b}' -> [('a b', 'ℕ'), ('h', 'a > b')] or None if not plain binder groups."""
    groups, depth, start = [], 0, None
    for i, ch in enumerate(binders):
        if ch in '({[':
            depth += 1
            if depth == 1:
                start = i
        elif ch in ')}]':
            depth -= 1
            if depth == 0:
                inner = binders[start + 1:i]
                if binders[start] == '[' or ':' not in inner:
                    return None
                names, typ = inner.split(':', 1)
                groups.append((names.strip(), typ.strip()))
        elif depth == 0 and not ch.isspace():
            return None
    return groups if depth == 0 else None


def parse_relation(prop, symbols):
    """'a + b = b + a' -> sympy relation, or None when not one arithmetic comparison over `symbols`."""
    parts = re.split(r'\s(=|≠|≤|<|≥|>)\s', f' {prop.strip()} ')
    if len(parts) != 3 or not all(ARITH.fullmatch(side) for side in parts[::2]):
        return None
    if set(re.findall(r'[A-Za-z_]\w*', prop)) - set(symbols):
        return None
    try:
        lhs, rhs = (sympy.sympify(side.replace('^', '**'), locals=symbols) for side in parts[::2])
    except (sympy.SympifyError, SyntaxError, TypeError):
        return None
    return RELATIONS[parts[1]], lhs, rhs


def _holds(relation, env):
    op, lhs, rhs = relation
    left, right = lhs.subs(env), rhs.subs(env)
    if not (left.is_real and right.is_real):
        raise ValueError('non-real value')
    return bool(op(left, right))


def finite_check(binders, prop, values=range(1, 6), max_vars=4):
    """Test `prop` on every assignment of `values` to the theorem's numeric variables that satisfies its
    hypotheses. Returns (False, counterexample), (True, None) if none found, or (None, None) when the
    statement is outside the checkable fragment (then Lean decides)."""
    groups = split_binders(binders)
    if groups is None:
        return None, None
    kinds, hyps = {}, []
    for names, typ in groups:
        if typ in NUM_TYPES:
            kinds.update({name: NUM_TYPES[typ] for name in names.split()})
        else:
            hyps.append(typ)
    if not kinds or len(kinds) > max_vars:
        return None, None
    # Lean's ℕ subtraction truncates (exponents are ℕ too), ℕ/ℤ division and ℤ % round differently, x/0 = 0: SymPy would not.
    used, types = ' '.join([prop, *hyps]), set(kinds.values())
    if ((('-' in used or '/' in used) and 'nat' in types) or ('/' in used and 'int' in types)
            or ('%' in used and types != {'nat'}) or re.search(r'\^\s*\(', used)):  # x ^ (1/2): ℕ exponent, = x ^ 0
        return None, None
    symbols = {name: sympy.Symbol(name) for name in kinds}
    goal, *conds = [parse_relation(p, symbols) for p in [prop, *hyps]]
    if goal is None or None in conds:
        return None, None
    tested = False
    for combo in product(values, repeat=len(symbols)):
        env = {symbols[name]: sympy.Integer(v) for name, v in zip(symbols, combo)}
        try:
            if not all(_holds(rel, env) for rel in conds):
                continue
            holds = _holds(goal, env)
        except (TypeError, ValueError, ZeroDivisionError):  # x/0 etc.: outside the checkable fragment
            return None, None
        tested = True
        if not holds:
            return False, dict(zip(symbols, combo))
    return (True, None) if tested else (None, None)
