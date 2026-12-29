"""Build a 100% solver-verified, step-by-step deductive corpus in Qwen3 native <think> format.

Eliminates the "oracle spoiler" collapse found in sft_v1 by ensuring EVERY training target
contains explicit intermediate computations + a compact Verify check wrapped inside:
  <think>
  ...step-by-step deduction...
  Verify: ...
  </think>

  ANSWER: <clean_answer>

Three balanced, strictly decontaminated pillars (all <= max_seq_tokens so 0 truncation & 0 WDDM paging):
  1. Starter Kit (8 official families, L1-L3): real multi-step solutions from kit/train.jsonl,
     filtered to <= max_seq_tokens, verified by official normalize_answer, excluding kit_val_ids & dev.
  2. Re-Solved Step-by-Step Procedural Traces (non-heldout tasks from Reasoning & Family generators):
     generated with FULL intermediate arithmetic / graph-hop / elimination steps (never 1-line spoilers!).
  3. 8 Custom Indian-Aptitude OOD Unseen-Proxy Generators (strictly disjoint from the 5 sacred held-out
     unseen eval families: grid, social_lookup, clock, photo, turns):
       - syllogisms (exact set-theoretic quantifier solver)
       - coded_inequalities (transitive DAG closure solver)
       - knights_knaves (exact truth-table SAT solver with unique-solution check)
       - mini_sudoku_4x4 (constraint propagation solver on 4x4 grid)
       - venn_inclusion (2/3-set inclusion-exclusion algebraic solver)
       - machine_input_output (multi-step word/number rearrangement state machine)
       - operator_swap_bodmas (permuted arithmetic symbol evaluator)
       - combinatorics_count (exact integer permutations/combinations/handshakes)
"""
import collections, datetime as dt, hashlib, itertools, json, math, os, random, re, sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, SYSTEM, kit_evaluate, p, read_jsonl  # noqa: E402

NAMES = (
    "Aarav Aditi Arjun Asha Dev Divya Gaurav Harsh Isha Kabir Kiran Leela Manav Meera "
    "Neha Nikhil Nisha Omkar Pooja Pranav Priya Rahul Raj Rheaohan Rohit Sana Sid Sneha "
    "Swati Tara Uma Varun Vikram Zara"
).replace("Rheaohan", "Rhea Rohan").split()


def norm_hash(q):
    return hashlib.sha256(re.sub(r"\s+", " ", q.strip().lower()).encode("utf-8")).hexdigest()


def delex_fingerprint(q):
    s = q.lower()
    for nm in NAMES:
        s = re.sub(rf"\b{nm.lower()}\b", "<name>", s)
    s = re.sub(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", "<day>", s)
    s = re.sub(r"\b(?:north-east|north-west|south-east|south-west|north|south|east|west)\b", "<dir>", s)
    s = re.sub(r"-?\d+(?:\.\d+)?", "<num>", s)
    return hashlib.sha256(re.sub(r"\s+", " ", s).strip().encode("utf-8")).hexdigest()


def wrap_think(steps_text, verify_line, answer):
    answer = str(answer).strip()
    assert answer and "\n" not in answer and len(answer) <= 64, f"Bad answer: {answer!r}"
    body = steps_text.strip()
    if verify_line:
        body = f"{body}\nVerify: {verify_line.strip()}"
    return f"<think>\n{body}\n</think>\n\nANSWER: {answer}"


def make_row(rid, source, task, atype, question, steps_text, verify_line, answer):
    ans = str(answer).strip()
    if atype in kit_evaluate.ANSWER_TYPES:
        canon = kit_evaluate.normalize_answer(ans, atype)
        assert canon != "", f"Failed official normalizer: {rid} {atype} {ans!r}"
        ans = canon if atype in ("integer", "decimal", "day", "direction") else ans
    assistant = wrap_think(steps_text, verify_line, ans)
    return dict(
        id=rid,
        source=source,
        task=task,
        family_split="train",
        answer_type=atype,
        answer=ans,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": assistant},
        ],
    )


# ---------------------------------------------------------------------------
# Pillar 2: Re-compiled FULL step-by-step traces for non-heldout procedural tasks
# (Held-out unseen NEVER generated here: grid, social_lookup, clock, photo, turns)
# ---------------------------------------------------------------------------
def gen_step_differences(rng, idx):
    n = rng.choice([5, 6, 7])
    x = rng.randint(-60, 120)
    d = rng.choice([-1, 1]) * rng.randint(2, 25)
    k = rng.choice([-1, 1]) * rng.randint(2, 18)
    a = [x + i * d + i * (i - 1) * k // 2 for i in range(n + 1)]
    seq_str = ", ".join(map(str, a[:-1]))
    q = f"Find the next term in the sequence [{seq_str}, ?], given that the second difference is constant. Answer with just the integer."
    d1 = [a[i + 1] - a[i] for i in range(len(a) - 2)]
    d2 = [d1[i + 1] - d1[i] for i in range(len(d1) - 1)]
    assert all(v == k for v in d2)
    next_d1 = d1[-1] + k
    ans = a[-2] + next_d1
    assert ans == a[-1]
    steps = (
        f"Setup: Sequence has {len(a)-1} terms: {seq_str}. Second difference is constant.\n"
        f"Deduce:\n"
        f"1. First differences: " + ", ".join(f"{a[i+1]} - ({a[i]}) = {d1[i]}" for i in range(len(d1))) + ".\n"
        f"2. Second differences: " + ", ".join(f"{d1[i+1]} - ({d1[i]}) = {d2[i]}" for i in range(len(d2))) + f" (constant = {k}).\n"
        f"3. Next first difference = {d1[-1]} + ({k}) = {next_d1}.\n"
        f"4. Next term = {a[-2]} + ({next_d1}) = {ans}."
    )
    ver = f"{ans} - ({a[-2]}) = {next_d1}, and {next_d1} - ({d1[-1]}) = {k} (matches constant second difference)."
    return make_row(f"step-diff-{idx:05d}", "procedural_step", "differences", "integer", q, steps, ver, ans)


def gen_step_interleaved(rng, idx):
    n = rng.choice([7, 8, 9])
    x, y = rng.randint(-50, 100), rng.randint(-50, 100)
    d = rng.choice([-1, 1]) * rng.randint(2, 24)
    k = rng.choice([-1, 1]) * rng.randint(2, 24)
    if d == k:
        k += 3
    a = [(x, y)[i % 2] + (i // 2) * (d, k)[i % 2] for i in range(n + 1)]
    seq_str = ", ".join(map(str, a[:-1]))
    q = f"Extend the sequence [{seq_str}, ?] by one term, given that odd and even positions each form an arithmetic progression. Answer with just the integer."
    target_parity = (len(a) - 1) % 2
    sub = [a[i] for i in range(target_parity, len(a) - 1, 2)]
    step = sub[1] - sub[0]
    ans = sub[-1] + step
    assert ans == a[-1]
    pos_label = "1-indexed odd positions (1, 3, 5, ...)" if target_parity == 0 else "1-indexed even positions (2, 4, 6, ...)"
    steps = (
        f"Setup: Missing term is at 1-indexed position {len(a)}, which belongs to {pos_label}.\n"
        f"Deduce:\n"
        f"1. Extract that subsequence: {', '.join(map(str, sub))}.\n"
        f"2. Common difference: {sub[1]} - ({sub[0]}) = {step}"
        + (f", and {sub[2]} - ({sub[1]}) = {sub[2]-sub[1]}." if len(sub) > 2 else ".") + "\n"
        f"3. Next term = {sub[-1]} + ({step}) = {ans}."
    )
    ver = f"Subsequence {', '.join(map(str, sub + [ans]))} has constant step {step}."
    return make_row(f"step-inter-{idx:05d}", "procedural_step", "interleaved", "integer", q, steps, ver, ans)


def gen_step_calendar_mod(rng, idx):
    year = rng.randint(1950, 2080)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    d0 = dt.date(year, month, day)
    days = rng.randint(25, 1800)
    end = d0 + dt.timedelta(days=days)
    q_div, rem = divmod(days, 7)
    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    w0 = d0.weekday()
    ans = end.strftime("%A")
    assert weekdays[(w0 + rem) % 7] == ans
    q = f"{d0.isoformat()} is a {d0:%A}. Which day of the week falls {days} days later? Answer with just the day of the week."
    walk = " -> ".join(weekdays[(w0 + s) % 7] for s in range(rem + 1))
    steps = (
        f"Setup: Start day = {d0:%A} (index {w0}). Offset = +{days} days.\n"
        f"Deduce:\n"
        f"1. Divide {days} by 7: 7 * {q_div} = {7 * q_div}.\n"
        f"2. Remainder = {days} - {7 * q_div} = {rem} odd day(s).\n"
        f"3. Advance {rem} day(s) from {d0:%A}: {walk}."
    )
    ver = f"7 * {q_div} + {rem} = {days}, and {d0:%A} + {rem} day(s) = {ans}."
    return make_row(f"step-cal-{idx:05d}", "procedural_step", "calendar_mod", "day", q, steps, ver, ans)


def gen_step_ranking_chain(rng, idx):
    n = rng.choice([5, 6, 7])
    ppl = rng.sample(NAMES, n)
    clues = []
    pairs = list(zip(ppl, ppl[1:]))
    rng.shuffle(pairs)
    for x, y in pairs:
        if rng.random() < 0.5:
            clues.append((f"{x} finished before {y}", x, y))
        else:
            clues.append((f"{y} finished after {x}", x, y))
    pos = rng.randrange(n)
    clue_text = ". ".join(c[0] for c in clues) + "."
    q = f"In a race with no ties among {n} runners: {clue_text} Who finished in position {pos+1} (where 1 is first)? Answer with just the name."
    rel_lines = [f"'{c[0]}' => {c[1]} < {c[2]}" for c in clues]
    chain = " < ".join(ppl)
    ans = ppl[pos]
    steps = (
        f"Setup: Order {n} runners from 1st (earliest) to {n}th (latest).\n"
        f"Constraints:\n- " + "\n- ".join(rel_lines) + "\n"
        f"Deduce:\n"
        f"1. Chain the pairwise strict inequalities together: {chain}.\n"
        f"2. Read off 1-indexed positions: " + ", ".join(f"{i+1}={p_i}" for i, p_i in enumerate(ppl)) + ".\n"
        f"3. Position {pos+1} is {ans}."
    )
    ver = f"All {len(clues)} ordering clues hold in {chain}; index {pos+1} is {ans}."
    return make_row(f"step-rank-{idx:05d}", "procedural_step", "ranking_chain", "name", q, steps, ver, ans)


def gen_step_swaps(rng, idx):
    n = rng.choice([5, 6, 7])
    ppl = rng.sample(NAMES, n)
    state = ppl[:]
    swaps = []
    step_lines = [f"Initial: " + ", ".join(f"{k+1}:{v}" for k, v in enumerate(state))]
    for s in range(rng.randint(3, 5)):
        u, v = sorted(rng.sample(range(n), 2))
        swaps.append((u + 1, v + 1))
        state[u], state[v] = state[v], state[u]
        step_lines.append(f"After swap ({u+1} <-> {v+1}): " + ", ".join(f"{k+1}:{val}" for k, val in enumerate(state)))
    target = rng.randrange(n)
    ans = state[target]
    swap_desc = ", then ".join(f"position {u} with position {v}" for u, v in swaps)
    q = f"Positions 1 to {n} initially hold {', '.join(ppl)}, in that order. Swap {swap_desc}. Who ends up in position {target+1}? Answer with just the name."
    steps = (
        f"Setup: Track the full array of {n} positions through {len(swaps)} swaps.\n"
        f"Deduce:\n- " + "\n- ".join(step_lines) + f"\nPosition {target+1} at the end holds {ans}."
    )
    ver = f"Permutation preserves all {n} distinct names; slot {target+1} = {ans}."
    return make_row(f"step-swap-{idx:05d}", "procedural_step", "swaps", "name", q, steps, ver, ans)


def gen_step_kinship_coded(rng, idx):
    p = rng.sample(NAMES, 6)
    symbols = rng.sample(["@", "#", "$", "%", "&", "+"], 3)
    roles = ["parent", "child", "sibling"]
    sym_map = dict(zip(roles, symbols))
    routes = [
        (["parent", "parent"], ("grandfather", "grandmother")),
        (["child", "child"], ("grandson", "granddaughter")),
        (["sibling", "parent"], ("uncle", "aunt")),
        (["child", "sibling"], ("nephew", "niece")),
    ]
    route, terms = rng.choice(routes)
    g = rng.randrange(2)
    sex = ["male", "female"][g]
    ans = terms[g]
    legend = [f"'X {sym_map[r]} Y' means X is a {r} of Y" for r in roles]
    rng.shuffle(legend)
    chain_people = p[: len(route) + 1]
    links = [f"{chain_people[i]} {sym_map[r]} {chain_people[i+1]}" for i, r in enumerate(route)]
    distractors = [f"{p[4]} {sym_map['parent']} {chain_people[0]}", f"{p[5]} {sym_map['child']} {chain_people[-1]}"]
    all_facts = links + distractors + [f"{chain_people[0]} is {sex}"]
    rng.shuffle(all_facts)
    q = ". ".join(legend + all_facts) + f". How is {chain_people[0]} related to {chain_people[-1]}? Answer with just the word."
    decode_lines = [f"{chain_people[i]} {sym_map[r]} {chain_people[i+1]} => {chain_people[i]} is a {r} of {chain_people[i+1]}" for i, r in enumerate(route)]
    steps = (
        f"Setup: Decode operators connecting {chain_people[0]} to {chain_people[-1]}.\n"
        f"Constraints:\n- " + "\n- ".join(f"{sym_map[r]} = {r}" for r in roles) + "\n"
        f"Deduce:\n- " + "\n- ".join(decode_lines) + "\n"
        f"Combining links: {chain_people[0]} is a {route[0]} of a {route[1]} of {chain_people[-1]}.\n"
        f"Since {chain_people[0]} is {sex}, the exact kinship term is {ans}."
    )
    ver = f"Path {chain_people[0]} -> {chain_people[1]} -> {chain_people[2]} ({route[0]} of {route[1]}, {sex}) = {ans}."
    return make_row(f"step-kincoded-{idx:05d}", "procedural_step", "coded_kinship", "word", q, steps, ver, ans)


# ---------------------------------------------------------------------------
# Pillar 3: 8 Custom Indian-Aptitude OOD Unseen-Proxy Generators (100% verified)
# ---------------------------------------------------------------------------
def gen_ood_syllogism(rng, idx):
    nouns = rng.sample(["archers", "bakers", "coders", "dancers", "editors", "farmers", "geologists", "historians", "inventors", "judges"], 3)
    A, B, C = nouns
    # Exact finite-universe enumeration over all non-empty 2^3 - 1 = 7 Venn region assignments (bitmask over 7 regions)
    # Regions of (A, B, C): r in 1..7 where bit0=A, bit1=B, bit2=C
    rel_types = [
        ("All {X} are {Y}", lambda m, bx, by: (m & bx) != 0 and (m & bx & ~by) == 0),
        ("No {X} are {Y}", lambda m, bx, by: (m & bx) != 0 and (m & by) != 0 and (m & bx & by) == 0),
        ("Some {X} are {Y}", lambda m, bx, by: (m & bx & by) != 0),
        ("Only a few {X} are {Y}", lambda m, bx, by: (m & bx & by) != 0 and (m & bx & ~by) != 0),
    ]
    # masks over 7 regions (1..7): bit (r-1) indicates region r is non-empty
    bA = sum(1 << (r - 1) for r in range(1, 8) if r & 1)
    bB = sum(1 << (r - 1) for r in range(1, 8) if r & 2)
    bC = sum(1 << (r - 1) for r in range(1, 8) if r & 4)
    for _ in range(40):
        t1, fn1 = rng.choice(rel_types)
        t2, fn2 = rng.choice(rel_types)
        s1 = t1.format(X=A, Y=B)
        s2 = t2.format(X=B, Y=C)
        valid_models = [
            m for m in range(1, 128)
            if (m & bA) and (m & bB) and (m & bC) and fn1(m, bA, bB) and fn2(m, bB, bC)
        ]
        if not valid_models:
            continue
        concl_defs = [
            (f"Some {A} are {C}", lambda m: (m & bA & bC) != 0),
            (f"All {A} are {C}", lambda m: (m & bA & ~bC) == 0),
            (f"No {A} are {C}", lambda m: (m & bA & bC) == 0),
            (f"Some {A} are not {C}", lambda m: (m & bA & ~bC) != 0),
            (f"Some {C} are {A}", lambda m: (m & bC & bA) != 0),
        ]
        c1, c2 = rng.sample(concl_defs, 2)
        ok1 = all(c1[1](m) for m in valid_models)
        ok2 = all(c2[1](m) for m in valid_models)
        ans = "both" if (ok1 and ok2) else ("first" if ok1 else ("second" if ok2 else "neither"))
        q = (
            f"Statements:\n1. {s1}.\n2. {s2}.\n"
            f"Conclusions:\nI. {c1[0]}.\nII. {c2[0]}.\n"
            f"Assuming the statements are true (and each category is non-empty), which conclusions logically follow in every possible Venn diagram? "
            f"Answer with just one word: first, second, both, or neither."
        )
        steps = (
            f"Setup: Categories A={A}, B={B}, C={C} (all non-empty). Test whether I and II hold across ALL valid Venn models.\n"
            f"Constraints:\n- Premise 1: {s1}.\n- Premise 2: {s2}.\n"
            f"Deduce:\n"
            f"1. Across all {len(valid_models)} valid Venn region configurations satisfying Premises 1 & 2:\n"
            f"   - Conclusion I ('{c1[0]}'): {'holds in every model (VALID)' if ok1 else 'fails in at least one counterexample model (INVALID)'}.\n"
            f"   - Conclusion II ('{c2[0]}'): {'holds in every model (VALID)' if ok2 else 'fails in at least one counterexample model (INVALID)'}.\n"
            f"2. Therefore, the set of valid conclusions is '{ans}'."
        )
        ver = f"I={ok1}, II={ok2} across all {len(valid_models)} satisfying Venn diagrams -> {ans}."
        return make_row(f"ood-syll-{idx:05d}", "ood_aptitude", "syllogisms", "word", q, steps, ver, ans)
    return None


def gen_ood_inequalities(rng, idx):
    vars_ = rng.sample(["P", "Q", "R", "S", "T", "U", "V", "W"], 5)
    ops = [rng.choice([">", ">=", "=", "<", "<="]) for _ in range(4)]
    chain_str = " ".join(f"{vars_[i]} {ops[i]}" for i in range(4)) + f" {vars_[4]}"
    # Exact check over all 5^5 tuples in {0,1,2,3,4}^5
    def check_op(a, op, b):
        return (a > b if op == ">" else a >= b if op == ">=" else a == b if op == "=" else a < b if op == "<" else a <= b)
    models = [
        tup for tup in itertools.product(range(5), repeat=5)
        if all(check_op(tup[i], ops[i], tup[i + 1]) for i in range(4))
    ]
    assert models
    u, v = sorted(rng.sample(range(5), 2))
    while u + 1 == v and v - u < 2:
        u, v = sorted(rng.sample(range(5), 2))
    cand_ops = [">", ">=", "<", "<=", "="]
    c1_op, c2_op = rng.sample(cand_ops, 2)
    ok1 = all(check_op(m[u], c1_op, m[v]) for m in models)
    ok2 = all(check_op(m[u], c2_op, m[v]) for m in models)
    ans = "both" if (ok1 and ok2) else ("first" if ok1 else ("second" if ok2 else "neither"))
    q = (
        f"Given the statement: {chain_str}.\n"
        f"Conclusions:\nI. {vars_[u]} {c1_op} {vars_[v]}\nII. {vars_[u]} {c2_op} {vars_[v]}\n"
        f"Which conclusion is definitely true? Answer with just one word: first, second, both, or neither."
    )
    sub_chain = " ".join(f"{vars_[i]} {ops[i]}" for i in range(u, v)) + f" {vars_[v]}"
    sub_ops = ops[u:v]
    has_gt = any(o in (">", ">=") for o in sub_ops)
    has_lt = any(o in ("<", "<=") for o in sub_ops)
    if has_gt and has_lt:
        rel_summary = f"opposite inequality signs appear between {vars_[u]} and {vars_[v]}, so no definite relation holds"
    elif all(o == "=" for o in sub_ops):
        rel_summary = f"all links are '=', so {vars_[u]} = {vars_[v]}"
    elif has_gt:
        strict = ">" if ">" in sub_ops else ">="
        rel_summary = f"all links point >= with {'at least one strict >' if strict == '>' else 'no strict >'}, giving {vars_[u]} {strict} {vars_[v]}"
    else:
        strict = "<" if "<" in sub_ops else "<="
        rel_summary = f"all links point <= with {'at least one strict <' if strict == '<' else 'no strict <'}, giving {vars_[u]} {strict} {vars_[v]}"
    steps = (
        f"Setup: Extract the path from {vars_[u]} to {vars_[v]}: {sub_chain}.\n"
        f"Deduce:\n"
        f"1. Along {sub_chain}, {rel_summary}.\n"
        f"2. Test I ({vars_[u]} {c1_op} {vars_[v]}): {'definitely true' if ok1 else 'not guaranteed'}.\n"
        f"3. Test II ({vars_[u]} {c2_op} {vars_[v]}): {'definitely true' if ok2 else 'not guaranteed'}.\n"
        f"4. Result: {ans}."
    )
    ver = f"Exhaustive check across {len(models)} valid assignments gives I={ok1}, II={ok2} -> {ans}."
    return make_row(f"ood-ineq-{idx:05d}", "ood_aptitude", "coded_inequalities", "word", q, steps, ver, ans)


def gen_ood_knights_knaves(rng, idx):
    ppl = rng.sample(NAMES, 3)
    for _ in range(60):
        # Generate 3 claims among (A, B, C); truth assignment t in {0,1}^3 (1=Knight, 0=Knave)
        claims = []
        for i in range(3):
            j = (i + 1) % 3
            k = (i + 2) % 3
            kind = rng.randrange(4)
            if kind == 0:
                claims.append((f"{ppl[j]} is a knave", lambda t, j=j: t[j] == 0))
            elif kind == 1:
                claims.append((f"{ppl[j]} and {ppl[k]} are the same type", lambda t, j=j, k=k: t[j] == t[k]))
            elif kind == 2:
                claims.append((f"at least one of {ppl[j]} or {ppl[k]} is a knight", lambda t, j=j, k=k: (t[j] == 1 or t[k] == 1)))
            else:
                claims.append((f"exactly one of us three is a knight", lambda t: sum(t) == 1))
        sols = [
            t for t in itertools.product([0, 1], repeat=3)
            if all((t[i] == 1) == claims[i][1](t) for i in range(3))
        ]
        if len(sols) != 1:
            continue
        sol = sols[0]
        ask_mode = rng.randrange(2)
        if ask_mode == 0:
            ans = str(sum(sol))
            atype = "integer"
            q_tail = "How many knights are there among the three? Answer with just the integer."
        else:
            target = rng.randrange(3)
            ans = "knight" if sol[target] == 1 else "knave"
            atype = "word"
            q_tail = f"Is {ppl[target]} a knight or a knave? Answer with just the word."
        stmt_lines = "\n".join(f"- {ppl[i]} says: \"{claims[i][0]}.\"" for i in range(3))
        q = (
            f"Each of {ppl[0]}, {ppl[1]} and {ppl[2]} is either a knight (always tells the truth) or a knave (always lies).\n"
            f"{stmt_lines}\n{q_tail}"
        )
        eval_lines = []
        for t in itertools.product([0, 1], repeat=3):
            ok = all((t[i] == 1) == claims[i][1](t) for i in range(3))
            if ok or sum(t) == sum(sol):
                lbl = ", ".join(f"{ppl[i]}={'K' if t[i] else 'L'}" for i in range(3))
                eval_lines.append(f"Case ({lbl}): {'ALL 3 statements consistent (VALID)' if ok else 'contradiction'}")
        sol_desc = ", ".join(f"{ppl[i]}={'knight' if sol[i] else 'knave'}" for i in range(3))
        steps = (
            f"Setup: Let K=knight (truth), L=knave (false). A speaker's truth value must equal their claim's truth value.\n"
            f"Deduce:\n- " + "\n- ".join(eval_lines[:5]) + "\n"
            f"Unique satisfying assignment: {sol_desc}.\n"
            f"Therefore the answer is {ans}."
        )
        ver = f"Under ({sol_desc}), every speaker's truth status matches their statement; unique solution -> {ans}."
        return make_row(f"ood-kk-{idx:05d}", "ood_aptitude", "knights_knaves", atype, q, steps, ver, ans)
    return None


def gen_ood_mini_sudoku(rng, idx):
    # Base valid 4x4 Sudoku with 2x2 boxes
    base = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
    digits = [1, 2, 3, 4]
    perm = rng.sample(digits, 4)
    grid = [[perm[v - 1] for v in row] for row in base]
    if rng.random() < 0.5:
        grid[0], grid[1] = grid[1], grid[0]
    if rng.random() < 0.5:
        grid[2], grid[3] = grid[3], grid[2]
    tr, tc = rng.randrange(4), rng.randrange(4)
    ans = grid[tr][tc]
    # Remove target + 3 other non-conflicting cells while keeping target directly deducible from its row/col/box
    shown = [row[:] for row in grid]
    shown[tr][tc] = 0
    other_cells = [(r, c) for r in range(4) for c in range(4) if (r, c) != (tr, tc) and r != tr and c != tc]
    for r, c in rng.sample(other_cells, 4):
        shown[r][c] = 0
    row_str = "\n".join(" ".join("?" if (r == tr and c == tc) else ("_" if shown[r][c] == 0 else str(shown[r][c])) for c in range(4)) for r in range(4))
    q = (
        f"In this 4x4 Mini-Sudoku, every row, every column, and every 2x2 corner box contains the digits 1, 2, 3, 4 exactly once "
        f"('_' and '?' are blank cells):\n{row_str}\nWhat digit goes in the '?' cell at row {tr+1}, column {tc+1}? Answer with just the integer."
    )
    row_vals = sorted(shown[tr][c] for c in range(4) if shown[tr][c] != 0)
    col_vals = sorted(shown[r][tc] for r in range(4) if shown[r][tc] != 0)
    steps = (
        f"Setup: Cell '?' is at row {tr+1}, column {tc+1}. Digits {row_vals} already appear in row {tr+1}.\n"
        f"Deduce:\n"
        f"1. Row {tr+1} already has {row_vals}, leaving {{1, 2, 3, 4}} \\ {set(row_vals)} = {{{ans}}}.\n"
        f"2. Column {tc+1} already has {col_vals}, which also excludes {col_vals} and leaves {ans}."
    )
    ver = f"Placing {ans} at ({tr+1},{tc+1}) makes row {tr+1} and column {tc+1} each contain {{1,2,3,4}} without duplicates."
    return make_row(f"ood-sudoku-{idx:05d}", "ood_aptitude", "mini_sudoku_4x4", "integer", q, steps, ver, ans)


def gen_ood_venn(rng, idx):
    s1, s2 = rng.sample(["Cricket", "Chess", "Football", "Badminton", "Tennis", "Hockey"], 2)
    only1 = rng.randint(12, 65)
    only2 = rng.randint(12, 65)
    both = rng.randint(8, 45)
    neither = rng.randint(5, 35)
    tot = only1 + only2 + both + neither
    A = only1 + both
    B = only2 + both
    mode = rng.randrange(3)
    if mode == 0:
        q = (
            f"In a club of {tot} students, {A} play {s1}, {B} play {s2}, and {neither} play neither sport. "
            f"How many students play both {s1} and {s2}? Answer with just the integer."
        )
        union = tot - neither
        ans = A + B - union
        assert ans == both
        steps = (
            f"Setup: Total = {tot}, |A| = {A} ({s1}), |B| = {B} ({s2}), Neither = {neither}.\n"
            f"Deduce:\n"
            f"1. Students playing at least one sport: |A U B| = {tot} - {neither} = {union}.\n"
            f"2. By inclusion-exclusion, |A n B| = |A| + |B| - |A U B| = {A} + {B} - {union} = {ans}."
        )
        ver = f"Only {s1} = {A}-{ans}={only1}, Only {s2} = {B}-{ans}={only2}; {only1}+{only2}+{ans}+{neither} = {tot}."
    elif mode == 1:
        q = (
            f"In a survey of {tot} people, {A} use {s1}, {B} use {s2}, and {both} use both. "
            f"How many people use neither? Answer with just the integer."
        )
        union = A + B - both
        ans = tot - union
        assert ans == neither
        steps = (
            f"Setup: Total = {tot}, |A| = {A}, |B| = {B}, |A n B| = {both}.\n"
            f"Deduce:\n"
            f"1. Inclusion-exclusion: |A U B| = {A} + {B} - {both} = {union}.\n"
            f"2. Neither = Total - |A U B| = {tot} - {union} = {ans}."
        )
        ver = f"|A U B| + Neither = {union} + {ans} = {tot}."
    else:
        q = (
            f"In a group of {tot} students, {A} play {s1}, {B} play {s2}, and {both} play both. "
            f"How many students play exactly one of the two sports? Answer with just the integer."
        )
        ans = (A - both) + (B - both)
        assert ans == only1 + only2
        steps = (
            f"Setup: |A| = {A}, |B| = {B}, |A n B| = {both}.\n"
            f"Deduce:\n"
            f"1. Only {s1} = {A} - {both} = {A - both}.\n"
            f"2. Only {s2} = {B} - {both} = {B - both}.\n"
            f"3. Exactly one = {A - both} + {B - both} = {ans}."
        )
        ver = f"({A - both}) + ({B - both}) = {ans}."
    return make_row(f"ood-venn-{idx:05d}", "ood_aptitude", "venn_inclusion", "integer", q, steps, ver, ans)


def gen_ood_machine_io(rng, idx):
    nums = rng.sample(range(11, 99), 5)
    rule_kind = rng.randrange(2)
    state = nums[:]
    trace = [f"Input: {' '.join(map(str, state))}"]
    if rule_kind == 0:
        desc = "In each step k (starting at Step 1), move the smallest remaining unsorted number to position k (1-indexed from the left), keeping the relative order of all other numbers unchanged."
        for k in range(3):
            rem = state[k:]
            m = min(rem)
            rem.remove(m)
            state = state[:k] + [m] + rem
            trace.append(f"Step {k+1} (place min={m} at pos {k+1}): {' '.join(map(str, state))}")
    else:
        desc = "In each step, reverse the list of numbers and then add 2 to every even-positioned element (positions 2 and 4, 1-indexed from the left)."
        for k in range(3):
            rev = state[::-1]
            state = [v + (2 if (i % 2 == 1) else 0) for i, v in enumerate(rev)]
            trace.append(f"Step {k+1} (reverse -> {' '.join(map(str, rev))}, +2 at pos 2,4): {' '.join(map(str, state))}")
    pos = rng.randrange(5)
    ans = state[pos]
    q = (
        f"A number rearrangement machine starts with Input: {' '.join(map(str, nums))}.\n"
        f"Rule: {desc}\n"
        f"What number is at position {pos+1} from the left after Step 3? Answer with just the integer."
    )
    steps = (
        f"Setup: Simulate 3 steps from Input and read position {pos+1}.\n"
        f"Deduce:\n- " + "\n- ".join(trace) + f"\nAt Step 3, position {pos+1} is {ans}."
    )
    ver = f"Step 3 array has 5 elements ({' '.join(map(str, state))}); index {pos+1} = {ans}."
    return make_row(f"ood-mio-{idx:05d}", "ood_aptitude", "machine_input_output", "integer", q, steps, ver, ans)


def gen_ood_operator_swap(rng, idx):
    # Expression: A op1 B op2 C op3 D evaluated under standard precedence AFTER symbol substitution
    syms = ["+", "-", "*"]
    perm = rng.sample(syms, 3)
    while perm == syms:
        perm = rng.sample(syms, 3)
    sub = dict(zip(syms, perm))
    a, b, c, d = rng.randint(3, 25), rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 15)
    o1, o2, o3 = rng.sample(syms, 3)
    raw_expr = f"{a} {o1} {b} {o2} {c} {o3} {d}"
    real_o1, real_o2, real_o3 = sub[o1], sub[o2], sub[o3]
    real_expr = f"{a} {real_o1} {b} {real_o2} {c} {real_o3} {d}"
    ans = eval(real_expr)
    rules = ", ".join(f"'{k}' means '{v}'" for k, v in sub.items())
    q = f"If {rules}, evaluate the expression {raw_expr} using standard BODMAS operator precedence (multiplication before addition/subtraction). Answer with just the integer."
    steps = (
        f"Setup: Substitute operators simultaneously in '{raw_expr}'.\n"
        f"Constraints: {rules}.\n"
        f"Deduce:\n"
        f"1. Substituted expression: {real_expr}.\n"
        f"2. Apply multiplication first, then left-to-right addition/subtraction: {real_expr} = {ans}."
    )
    ver = f"BODMAS evaluation of {real_expr} = {ans}."
    return make_row(f"ood-opswap-{idx:05d}", "ood_aptitude", "operator_swap_bodmas", "integer", q, steps, ver, ans)


def gen_ood_combinatorics(rng, idx):
    mode = rng.randrange(3)
    if mode == 0:
        n = rng.randint(6, 18)
        ans = n * (n - 1) // 2
        q = f"At a summit of {n} delegates, every delegate shakes hands with every other delegate exactly once. How many handshakes occur in total? Answer with just the integer."
        steps = (
            f"Setup: Choose unordered pairs from n = {n} delegates: C({n}, 2) = n(n - 1) / 2.\n"
            f"Deduce:\n1. {n} * {n - 1} = {n * (n - 1)}.\n2. {n * (n - 1)} / 2 = {ans}."
        )
        ver = f"2 * {ans} = {n * (n - 1)} = {n} * {n - 1}."
    elif mode == 1:
        n = rng.randint(5, 10)
        k = rng.randint(2, min(4, n - 1))
        ans = math.comb(n, k)
        q = f"In how many ways can a committee of {k} members be chosen from {n} candidates (where order does not matter)? Answer with just the integer."
        num_prod = " * ".join(str(n - i) for i in range(k))
        num_val = math.perm(n, k)
        den_val = math.factorial(k)
        steps = (
            f"Setup: Unordered selection => C({n}, {k}) = ({num_prod}) / {k}!.\n"
            f"Deduce:\n1. Numerator = {num_prod} = {num_val}.\n2. Denominator = {k}! = {den_val}.\n3. {num_val} / {den_val} = {ans}."
        )
        ver = f"{ans} * {den_val} = {num_val}."
    else:
        n = rng.randint(4, 8)
        k = rng.randint(2, 3)
        ans = math.perm(n, k)
        q = f"In how many ways can gold, silver{', and bronze' if k == 3 else ''} medals be awarded to {n} distinct finalists (no ties)? Answer with just the integer."
        factors = " * ".join(str(n - i) for i in range(k))
        steps = (
            f"Setup: Ordered arrangement of k = {k} distinct medals from n = {n} finalists => P({n}, {k}).\n"
            f"Deduce: {factors} = {ans}."
        )
        ver = f"P({n}, {k}) = {factors} = {ans}."
    return make_row(f"ood-comb-{idx:05d}", "ood_aptitude", "combinatorics_count", "integer", q, steps, ver, ans)


def main():
    from transformers import AutoTokenizer
    rng = random.Random(CFG["seed"] + 77)
    max_tokens = 680  # hard cap well inside 720 max_seq_tokens -> zero truncation & zero WDDM paging
    tok = AutoTokenizer.from_pretrained(p(CFG["paths"]["base_model"]))

    # Load existing validation & test sets to enforce 100% decontamination (exact + delexicalized)
    val_rows = read_jsonl(p("data", "validation.jsonl"))
    test_rows = read_jsonl(p("data", "test.jsonl"))
    kit_dev_unlab = read_jsonl(p("raw", "starter", "small_brain_big_reasoning_starter_kit", "data", "dev_unlabeled.jsonl"))

    forbidden_ids = {r["id"] for r in val_rows + test_rows}
    forbidden_exact = {norm_hash(r["messages"][1]["content"]) for r in val_rows + test_rows}
    forbidden_exact |= {norm_hash(r["question"]) for r in kit_dev_unlab}
    forbidden_delex = {delex_fingerprint(r["question"]) for r in kit_dev_unlab}

    def tok_len(row):
        txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=True)
        return len(tok(txt, add_special_tokens=False)["input_ids"])

    corpus = []
    seen_exact = set()
    stats = collections.Counter()

    def try_add(r):
        if r is None or r["id"] in forbidden_ids:
            return False
        q = r["messages"][1]["content"]
        eh = norm_hash(q)
        if eh in forbidden_exact or eh in seen_exact:
            stats["dropped_dup_or_eval"] += 1
            return False
        if r["source"] != "kit" and delex_fingerprint(q) in forbidden_delex:
            stats["dropped_delex_collision"] += 1
            return False
        L = tok_len(r)
        if L > max_tokens:
            stats["dropped_too_long"] += 1
            return False
        r["n_tokens"] = L
        seen_exact.add(eh)
        corpus.append(r)
        stats[f"kept_{r['source']}/{r['task']}"] += 1
        return True

    # 1. Pillar A: Official Starter Kit (8 families x 320 = 2,560 concise multi-step traces)
    kit_train = read_jsonl(p("raw", "starter", "small_brain_big_reasoning_starter_kit", "data", "train.jsonl"))
    by_fam = collections.defaultdict(list)
    for r in kit_train:
        if r["id"] not in forbidden_ids:
            by_fam[r["family"]].append(r)
    for fam in sorted(by_fam):
        lst = by_fam[fam][:]
        rng.shuffle(lst)
        kept = 0
        for r in lst:
            if kept >= 320:
                break
            sol = r["solution"].rstrip()
            m = list(re.finditer(r"^ANSWER\s*:.*$", sol, re.M))
            body = sol[: m[-1].start()].rstrip() if m else sol
            if len(body) < 40:
                continue
            canon = kit_evaluate.normalize_answer(r["answer"], r["answer_type"])
            if not canon:
                continue
            ver = f"Final {r['answer_type']} answer formatted cleanly: {r['answer'].strip()}."
            row = make_row(r["id"], "kit", fam, r["answer_type"], r["question"], body, ver, r["answer"].strip())
            if try_add(row):
                kept += 1

    # 2. Pillar B: Re-compiled FULL step-by-step procedural tasks (6 x 240 = 1,440)
    p2_gens = [
        gen_step_differences,
        gen_step_interleaved,
        gen_step_calendar_mod,
        gen_step_ranking_chain,
        gen_step_swaps,
        gen_step_kinship_coded,
    ]
    for gfn in p2_gens:
        kept, attempts = 0, 0
        while kept < 240 and attempts < 2000:
            attempts += 1
            if try_add(gfn(rng, attempts)):
                kept += 1

    # 3. Pillar C: 8 Custom Indian-Aptitude OOD Unseen-Proxy tasks (8 x 250 = 2,000)
    p3_gens = [
        gen_ood_syllogism,
        gen_ood_inequalities,
        gen_ood_knights_knaves,
        gen_ood_mini_sudoku,
        gen_ood_venn,
        gen_ood_machine_io,
        gen_ood_operator_swap,
        gen_ood_combinatorics,
    ]
    for gfn in p3_gens:
        kept, attempts = 0, 0
        while kept < 250 and attempts < 3000:
            attempts += 1
            if try_add(gfn(rng, attempts)):
                kept += 1

    rng.shuffle(corpus)
    out_path = p("data", "train_dft.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted(r["n_tokens"] for r in corpus)
    summary = dict(
        total_rows=len(corpus),
        by_source=dict(collections.Counter(r["source"] for r in corpus)),
        n_distinct_tasks=len({(r["source"], r["task"]) for r in corpus}),
        token_stats=dict(
            min=lens[0],
            p50=lens[len(lens) // 2],
            mean=round(sum(lens) / len(lens), 1),
            p95=lens[int(0.95 * len(lens))],
            max=lens[-1],
        ),
        counts=dict(sorted(stats.items())),
    )
    json.dump(summary, open(p("data", "processed", "train_dft_summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=2))


if __name__ == "__main__":
    main()
