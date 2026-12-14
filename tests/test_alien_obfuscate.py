"""M5B: `obfuscate=False` ALIEN ablation keeps the frozen default and is isomorphic to it."""

from __future__ import annotations

import hashlib

import pytest

from formal_core.alien_domains import _anonymize_problem, generate_alien_suite
from formal_core.certificates import problem_fingerprint
from formal_core.kernel import (
    applicable_actions,
    apply_world_action,
    applicable_oracles,
    ground_problem,
    query_oracle,
    transition,
)

# SHA-256 over the frozen seed=700 suite, recorded before `obfuscate` existed.
FROZEN_SEED700_HASH = "32101ca90a588fbc8429ae7a69561e5b08feee0b735d23ff74fbe9f4b868c4ee"

# Per-family offset of the alpha-renaming seed (see each `_build_alien_*`).
ANON_SEED_OFFSET = {
    "ALIEN_AUTH_DEPLOY": 10000,
    "ALIEN_DEP_RESOLVER": 20000,
    "ALIEN_LAB_ASSAY": 30000,
    "ALIEN_CIRCUIT_PATCH": 40000,
}


def _suite_hash(insts) -> str:
    h = hashlib.sha256()
    for i in insts:
        h.update(problem_fingerprint(i.problem).encode())
        h.update("".join(v.to_str() for v in i.hidden_world.values).encode())
        h.update(f"{i.domain_family}|{i.tier}|{i.solvable}|{i.seed}|{i.min_oracles}".encode())
    return h.hexdigest()


@pytest.fixture(scope="module")
def suites():
    return generate_alien_suite(seed=700), generate_alien_suite(seed=700, obfuscate=False)


def test_default_seed700_suite_bit_identical(suites):
    obf, _ = suites
    assert _suite_hash(obf) == FROZEN_SEED700_HASH
    assert _suite_hash(generate_alien_suite(seed=700, obfuscate=True)) == FROZEN_SEED700_HASH


def test_english_suite_keeps_meaningful_names(suites):
    obf, eng = suites
    assert len(eng) == len(obf) == 32
    for e, o in zip(eng, obf):
        assert (e.domain_family, e.tier, e.solvable, e.seed, e.min_oracles) == (
            o.domain_family, o.tier, o.solvable, o.seed, o.min_oracles,
        )
        names = [a.name for a in e.domain.actions] + [q.name for q in e.domain.oracles]
        names += [p.name for p in e.domain.predicates] + [t.name for t in e.domain.types]
        assert not any(n[:1] in "TPAQ" and n[1:].isdigit() for n in names), names
        assert all(o_.name[:1] != "O" or not o_.name[1:].isdigit() for o_ in e.problem.objects)


def test_obfuscated_is_exact_renaming_of_english(suites):
    """Isomorphism by construction: alpha-renaming the English instance gives the frozen one."""
    obf, eng = suites
    for e, o in zip(eng, obf):
        d, p, w = _anonymize_problem(e.domain, e.problem, e.hidden_world, seed=e.seed + ANON_SEED_OFFSET[e.domain_family])
        assert d.to_dict() == o.domain.to_dict()
        assert p.to_dict() == o.problem.to_dict()
        assert w == o.hidden_world


def _signature(gp, state, world, depth: int):
    """Name-free transition fingerprint: sorted branching structure up to `depth`."""
    if depth == 0:
        return (state.unknown_count(),)
    kids = []
    for a in applicable_actions(state, gp):
        kids.append(("A", _signature(gp, transition(state, a), apply_world_action(world, a), depth - 1)))
    for q in applicable_oracles(state, gp):
        kids.append(("Q", _signature(gp, query_oracle(state, q, world), world, depth - 1)))
    return (state.unknown_count(), tuple(sorted(kids)))


def test_transition_systems_isomorphic(suites):
    obf, eng = suites
    for e, o in zip(eng, obf):
        ge, go = ground_problem(e.problem), ground_problem(o.problem)
        assert (ge.num_atoms, len(ge.actions), len(ge.oracles), len(ge.goal)) == (
            go.num_atoms, len(go.actions), len(go.oracles), len(go.goal),
        )
        assert sorted(v.to_str() for v in e.hidden_world.values) == sorted(v.to_str() for v in o.hidden_world.values)
        assert _signature(ge, ge.initial_state, e.hidden_world, 2) == _signature(go, go.initial_state, o.hidden_world, 2)
