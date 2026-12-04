"""Graph of proof states with count-based novelty exploration.

A node is a goal `binders : type`, keyed by its whitespace-normalised text, so the same state reached by
different attempts is one node. A node's children are the goals its attempts produced: `have` subgoals
and the goal states Lean reported where a proof got stuck. Each round expands the open nodes with the
highest score

    1 / sqrt(visits + times reached)  +  share of children proved  -  depth_cost * depth

so new states are tried first, states reached over and over lose priority, and a parent rises again once
its children are proved (their proofs become Discovered lemmas that the parent's next attempt can use).
An attempt already verified at a node is never sent to Lean again; later attempts at a node see its failed
openings in the prompt and steer their latent thoughts away from the earlier attempts' thoughts.
"""
import math
import re
import zlib
from dataclasses import dataclass, field

SUPERSCRIPT = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹', '0123456789')


def state_key(binders, typ):
    return ' '.join(f'{binders} : {typ}'.split())


@dataclass(eq=False)
class Node:
    name: str
    binders: str
    typ: str
    depth: int
    reached: int = 1
    visits: int = 0
    proved: bool = False
    feedback: str = ''
    lemma: str = ''  # the saved Discovered declaration once proved
    thoughts: list = field(default_factory=list)    # latent thoughts of earlier attempts: the next ones avoid them
    approaches: list = field(default_factory=list)  # opening tactic of each failed attempt, shown in the prompt
    children: list = field(default_factory=list)
    parents: list = field(default_factory=list)


class ProofGraph:
    def __init__(self, name, binders, typ, max_depth=3, max_visits=3, depth_cost=0.15):
        self.nodes, self.tried = {}, set()
        self.max_depth, self.max_visits, self.depth_cost = max_depth, max_visits, depth_cost
        self.root = self.add(name, binders, typ)

    def add(self, name, binders, typ, parent=None):
        """The node for this goal (new or existing), linked under `parent`."""
        key = state_key(binders, typ)
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = Node(name, binders, typ, parent.depth + 1 if parent else 0)
        else:
            node.reached += 1
        if parent is not None and node is not parent and node not in parent.children:
            parent.children.append(node)
            node.parents.append(parent)
        return node

    def child_name(self, binders, typ):
        return f'{self.root.name}_{zlib.crc32(state_key(binders, typ).encode()):08x}'

    def score(self, node):
        progress = sum(c.proved for c in node.children) / len(node.children) if node.children else 0.0
        return 1 / math.sqrt(node.visits + node.reached) + progress - self.depth_cost * node.depth

    def select(self, k):
        """Up to k open nodes, best score first. The root stays open until the round budget ends."""
        open_nodes = [n for n in self.nodes.values() if not n.proved and n.depth <= self.max_depth
                      and (n is self.root or n.visits < self.max_visits)]
        return sorted(open_nodes, key=self.score, reverse=True)[:k]

    def novel(self, node, tactics):
        """True the first time this tactic script is tried at this node."""
        key = (state_key(node.binders, node.typ), ' '.join(tactics.split()))
        if key in self.tried:
            return False
        self.tried.add(key)
        return True


def goal_to_statement(goal):
    """Lean goal state ('a b : ℕ\\nh : a < b\\n⊢ a + 1 ≤ b') -> (binders, type), or None when it cannot be
    restated as a theorem (let-bound hypotheses, metavariables)."""
    lines = []
    for line in goal.splitlines():
        if line.startswith('case '):
            continue
        if line[:1].isspace() and lines:
            lines[-1] += ' ' + line.strip()  # pretty-printer continuation line
        elif line.strip():
            lines.append(line.strip())
    if not lines or not lines[-1].startswith('⊢'):
        return None
    binders = []
    for hyp in lines[:-1]:
        names, sep, typ = hyp.partition(' : ')
        if not sep or ':=' in typ:
            return None
        anonymous_instance = names.startswith('inst') and '✝' in names
        binders.append(f'[{typ}]' if anonymous_instance else f'({names} : {typ})')
    text = ' '.join(binders) + ' ⊢ ' + lines[-1][1:].strip()
    text = re.sub(r'✝([⁰¹²³⁴⁵⁶⁷⁸⁹]*)', lambda m: '_x' + m.group(1).translate(SUPERSCRIPT), text)
    if re.search(r'\?\w', text):
        return None
    binders, _, typ = text.partition(' ⊢ ')
    return binders.strip(), typ.strip()
