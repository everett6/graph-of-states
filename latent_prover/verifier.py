"""Lean 4 verification against Mathlib: a persistent `lean --server` that loads Mathlib once (about 60 s),
falling back to one `lake env lean --stdin --json` run per check (which reloads it every time).

All declarations of a round go into ONE Lean file (one Mathlib load). A declaration counts as proved only
if no error falls in its lines and the `#print axioms` we append after it reports nothing beyond
propext / Classical.choice / Quot.sound. That catches `sorry`, new axioms, and a block swallowed by an
earlier block's syntax error (its `#print axioms` never runs, so it fails).
"""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

from tools import sandboxed

LEAN_PROJECT = Path(os.environ.get('LEAN_PROJECT', Path(__file__).resolve().parent.parent / 'lean_env'))
LAKE = os.environ.get('LAKE', str(Path.home() / '.elan' / 'bin' / 'lake'))
ALLOWED_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}
# Model text is a tactic block; these let it escape the checked statement or the kernel.
BANNED = re.compile(r'\b(sorry|admit|axiom|unsafe|implemented_by|extern|opaque|native_decide|run_cmd|run_tac'
                    r'|elab|macro|syntax|notation|initialize)\b|set_option\s+debug|#(eval|exit|print|reduce)\b'
                    r'|^\s*(end|namespace|section)\b'
                    # a new command after the proof (decl() indents model text) would change how later checks
                    # in the same file, and every later preamble, read their statements: `instance : OfNat ℝ 2`
                    r'|^[ \t]+(?:@\[[^\n]*?\]\s*)?(?:(?:private|protected|noncomputable|local|scoped)\s+)*'
                    r'(instance|attribute|deriving|def|abbrev|theorem|lemma|example|structure|class|inductive'
                    r'|universe|variable)\b', re.M)


@dataclass
class LeanResult:
    ok: bool
    errors: list = field(default_factory=list)  # exact Lean messages, "line N: <message>"
    goals: list = field(default_factory=list)   # goal states quoted in error messages


class LeanServer:
    """`lean --server` (Lean's own language server, sandboxed like the one-off runs) holding one document.
    The header is elaborated once; each check replaces the text after it, and the server reuses the header's
    snapshot, as an editor does: the same elaborator and kernel, minus the Mathlib load. Lean's
    `textDocument/waitForDiagnostics` answers once every message for that version has been sent."""

    def __init__(self, header='import Mathlib\n'):
        self.header, self.version, self.ids = header, 0, 0
        # Lean's file worker runs `lake setup-file` (which may try to rebuild, e.g. ProofWidgets' npm step)
        # when it starts in a directory with a lakefile; from .lake it takes the imports from LEAN_PATH.
        here = LEAN_PROJECT / '.lake'
        self.uri = (here / 'Check.lean').as_uri()
        self.proc = subprocess.Popen(sandboxed([LAKE, '-d', str(LEAN_PROJECT), 'env', 'lean', '--server']), cwd=here,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.request('initialize', {'processId': None, 'rootUri': LEAN_PROJECT.as_uri(), 'capabilities': {}})
        self.send({'method': 'initialized', 'params': {}})
        self.send({'method': 'textDocument/didOpen', 'params': {'textDocument': {
            'uri': self.uri, 'languageId': 'lean4', 'version': 0, 'text': header}}})

    def send(self, message):
        body = json.dumps({'jsonrpc': '2.0', **message}).encode()
        self.proc.stdin.write(b'Content-Length: %d\r\n\r\n%s' % (len(body), body))
        self.proc.stdin.flush()

    def request(self, method, params, timeout=120):
        """Send a request and wait for its answer; returns the latest diagnostics of the current version."""
        self.ids += 1
        self.send({'id': self.ids, 'method': method, 'params': params})
        timer = threading.Timer(timeout, self.proc.kill)  # a hung server dies; the caller falls back
        timer.start()
        try:
            return self.read_until_answer()
        finally:
            timer.cancel()

    def read_until_answer(self):
        diagnostics = []
        while True:
            length = None
            while (line := self.proc.stdout.readline()) not in (b'\r\n', b''):
                if line.lower().startswith(b'content-length:'):
                    length = int(line.split(b':')[1])
            if length is None:
                raise RuntimeError('Lean server exited')
            message = json.loads(self.proc.stdout.read(length))
            if message.get('id') == self.ids and 'method' not in message:
                if 'error' in message:
                    raise RuntimeError(f'Lean server: {message["error"]}')
                return diagnostics
            if 'id' in message and 'method' in message:  # the server's own requests (e.g. registerCapability)
                self.send({'id': message['id'], 'result': None})
            elif (message.get('method') == 'textDocument/publishDiagnostics'
                  and message['params'].get('version') == self.version):
                diagnostics = message['params']['diagnostics']  # each one repeats the full list so far

    def check(self, body, timeout):
        """Same contract as lean_messages."""
        self.version += 1
        self.send({'method': 'textDocument/didChange', 'params': {
            'textDocument': {'uri': self.uri, 'version': self.version},
            'contentChanges': [{'text': self.header + body}]}})
        diagnostics = self.request('textDocument/waitForDiagnostics', {'uri': self.uri, 'version': self.version},
                                   timeout)
        severity, start = {1: 'error', 2: 'warning', 3: 'information', 4: 'hint'}, self.header.count('\n')
        messages = [(d['range']['start']['line'] - start, severity[d.get('severity', 1)], d['message'])
                    for d in diagnostics]  # LSP lines are 0-based
        if any(line < 0 and sev == 'error' for line, sev, _ in messages):  # every proof would fail: not our verdict
            raise RuntimeError(f'header failed: {messages[0][2][:300]}')
        return messages


SERVER = {'server': None, 'off': os.environ.get('LEAN_SERVER') == '0'}


def lean_messages(body, timeout):
    """Compile `body` (no import line) -> list of (line, severity, text), lines relative to `body`."""
    if not SERVER['off']:
        server = SERVER['server']
        try:
            server = SERVER['server'] = server or LeanServer()
            return server.check(body, timeout)
        except Exception as error:  # restart next time; if it never worked, stop trying
            if server is not None:
                server.proc.kill()
            SERVER['server'], SERVER['off'] = None, server is None or server.version <= 1
            print(f'Lean server failed ({error}); this check runs Lean once', file=sys.stderr)
    # Lean runs model text (`#eval`-style escapes are banned too): no network, read-only filesystem.
    proc = subprocess.run(sandboxed([LAKE, 'env', 'lean', '--stdin', '--json']), input='import Mathlib\n' + body,
                          cwd=LEAN_PROJECT, capture_output=True, text=True, timeout=timeout)
    messages = []
    for line in proc.stdout.splitlines():
        if line.startswith('{'):
            m = json.loads(line)
            messages.append((m['pos']['line'] - 2, m['severity'], m['data']))  # 1-based, after import line
    if not messages and proc.returncode != 0:
        raise RuntimeError(f'Lean failed to run: {proc.stderr[-2000:]}')
    return messages


def verify_many(decls, preamble='', timeout=900):
    """decls: list of (name, declaration text). preamble: already-verified Lean (discovered lemmas).
    Returns one LeanResult per declaration, from a single Lean run."""
    lines, spans, results = preamble.splitlines(), [], {}
    for name, text in decls:
        if BANNED.search(text) or text.count('/-') != text.count('-/'):
            results[name] = LeanResult(False, ['rejected: banned command or unbalanced comment'])
            continue
        start = len(lines)
        lines += ['', *text.splitlines(), f'#print axioms {name}']
        spans.append((name, start, len(lines)))
    messages = lean_messages('\n'.join(lines) + '\n', timeout) if spans else []
    preamble_errors = [f'line {ln}: {msg}' for ln, sev, msg in messages
                       if sev == 'error' and ln < len(preamble.splitlines())]
    for name, start, end in spans:
        mine = [(ln, sev, msg) for ln, sev, msg in messages if start <= ln < end]
        errors = preamble_errors + [f'line {ln - start}: {msg}' for ln, sev, msg in mine if sev == 'error']
        axioms = [msg for ln, sev, msg in mine if ln == end - 1 and 'axiom' in msg]
        used = set(re.findall(r'[\w.]+', axioms[0].split('[', 1)[1])) if axioms and '[' in axioms[0] else set()
        if not axioms and not errors:
            errors.append('declaration was not elaborated (swallowed by a syntax error?)')
        ok = not errors and bool(axioms) and used <= ALLOWED_AXIOMS
        if not ok and used - ALLOWED_AXIOMS:
            errors.append(f'uses disallowed axioms: {sorted(used - ALLOWED_AXIOMS)}')
        goals = [goal for _, sev, msg in mine if sev == 'error' and '⊢' in msg and '\n' in msg
                 for goal in msg.split('\n', 1)[1].split('\n\n') if '⊢' in goal]  # one state per goal
        results[name] = LeanResult(ok, errors, goals)
    return [results[name] for name, _ in decls]
