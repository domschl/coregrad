"""Progressive English-grounded & pure-symbolic curriculum generator for pyrenoia-DSL.

Builds deterministic, ToolExecutor-verified trajectories across 4 unified levels:
  Level 1 (Logic)     : English syllogism / Horn rules -> bind + calc(expr="prove(...)")
  Level 2 (Bindings)  : Multi-step word problems -> calc(expr="let a = ...; ...")
  Level 3 (Pipelines) : Series, filters, folds & bounded recursion -> calc(expr="1..n |> ...")
  Level 4 (Symbolic)  : Equations, systems, derivatives & integrals -> calc(expr="solve/diff/int(...)")
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from pyrenoia.synthetic.logic_gen import _OPEN_TRAIN_PREDS
from pyrenoia.tools.dsl import safe_dsl
from pyrenoia.tools.protocol import DEFAULT_SYSTEM_PROMPT, Turn, format_tool_call

_REAL_NOUNS = (
    "glimmer", "vortex", "beacon", "prism", "cipher", "nebula", "quartz", "helix",
    "vector", "lattice", "spire", "lantern", "falcon", "cobalt", "matrix", "signal",
    "anchor", "compass", "turbine", "crystal", "harbor", "ridge", "canyon", "delta",
    "summit", "tensor", "kernel", "module", "circuit", "reactor", "sensor", "widget",
)


@dataclass(frozen=True)
class VerifiableDSLTask:
    task_id: str
    level: str  # logic | bindings | pipelines | symbolic
    question: str
    expected_answer: str
    dsl_expr: str
    turns: list[Turn]


def _phrase_fact(rng: random.Random, ent: str, pred: str, varied: bool) -> str:
    if not varied:
        return f"{ent} is a {pred}."
    return rng.choice(
        (
            f"{ent} is a {pred}.",
            f"Suppose {ent} is classified as a {pred}.",
            f"We know that {ent} counts as a {pred}.",
        )
    )


def _phrase_imp(rng: random.Random, a: str, b: str, varied: bool) -> str:
    if not varied:
        return f"Every {a} is a {b}."
    return rng.choice(
        (
            f"Every {a} is a {b}.",
            f"All {a}s are {b}s.",
            f"If something is a {a}, it is also a {b}.",
            f"Any {a} automatically qualifies as a {b}.",
        )
    )


def _phrase_neg(rng: random.Random, a: str, b: str, varied: bool) -> str:
    if not varied:
        return f"No {a} is a {b}."
    return rng.choice(
        (
            f"No {a} is a {b}.",
            f"Nothing that is a {a} can be a {b}.",
            f"{a.capitalize()}s are never {b}s.",
        )
    )


def _make_logic_dsl(rng: random.Random, idx: int, varied: bool = False) -> VerifiableDSLTask:
    ent = rng.choice(["Ada", "Bram", "Kora", "Tavin", "Soren", "Lyra", "Miren", "Dalen"])
    depth = rng.randint(2, 6)
    mode = rng.choice(["pos", "neg", "unk", "conj"])
    # Mix real nouns and open-vocab pseudowords so the model learns general verbatim copying
    pool = _REAL_NOUNS if rng.random() < 0.35 else _OPEN_TRAIN_PREDS
    words = rng.sample(pool, depth + 3)

    # Pair each English premise with its BPE-aligned DSL clause so the model translates left-to-right (O(1) lookahead)
    pairs: list[tuple[str, str]] = [(_phrase_fact(rng, ent, words[0], varied), f"x : {words[0]}")]

    if mode == "pos":
        for i in range(depth):
            pairs.append((_phrase_imp(rng, words[i], words[i + 1], varied), f"{words[i]} -> {words[i + 1]}"))
    elif mode == "neg":
        for i in range(depth - 1):
            pairs.append((_phrase_imp(rng, words[i], words[i + 1], varied), f"{words[i]} -> {words[i + 1]}"))
        pairs.append((_phrase_neg(rng, words[depth - 1], words[depth], varied), f"{words[depth - 1]} -/> {words[depth]}"))
    elif mode == "unk":
        brk = rng.randint(1, depth - 1)
        for i in range(depth):
            if i == brk:
                pairs.append((_phrase_imp(rng, words[i + 1], words[i], varied), f"{words[i + 1]} -> {words[i]}"))
            else:
                pairs.append((_phrase_imp(rng, words[i], words[i + 1], varied), f"{words[i]} -> {words[i + 1]}"))
    else:  # conj
        extra_w = words[depth + 1]
        pairs.append((_phrase_fact(rng, ent, extra_w, varied), f"x : {extra_w}"))
        join = max(1, depth // 2)
        for i in range(depth):
            if i == join:
                conj_txt = (
                    rng.choice(
                        (
                            f"Anything that is both a {words[i]} and a {extra_w} is a {words[i + 1]}.",
                            f"If an item is both a {words[i]} and a {extra_w}, it must be a {words[i + 1]}.",
                        )
                    )
                    if varied
                    else f"Anything that is both a {words[i]} and a {extra_w} is a {words[i + 1]}."
                )
                pairs.append((conj_txt, f"{words[i]} & {extra_w} -> {words[i + 1]}"))
            else:
                pairs.append((_phrase_imp(rng, words[i], words[i + 1], varied), f"{words[i]} -> {words[i + 1]}"))

    rng.shuffle(pairs)
    en_lines = [p[0] for p in pairs]
    clauses = [p[1] for p in pairs]
    target_w = words[depth]
    expr = f"prove([ {', '.join(clauses)} ], x : {target_w})"
    ans = safe_dsl(expr)
    if not varied:
        q = (
            f"Rules: {' '.join(en_lines)}\n"
            f"Based strictly on these rules, is {ent} a {target_w}? Answer True, False, or Unknown."
        )
    else:
        body = " ".join(en_lines)
        q = rng.choice(
            (
                f"Rules: {body}\nBased strictly on these rules, is {ent} a {target_w}? Answer True, False, or Unknown.",
                f"{body} From these facts alone, does it follow that {ent} is a {target_w}? (True, False, or Unknown)",
                f"Given: {body}\nDetermine whether {ent} is a {target_w}. Reply True, False, or Unknown.",
            )
        )
    think = f"Translate rules left-to-right for x = {ent} and verify goal x : {target_w} via prove()."
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", think),
        Turn("call", format_tool_call("calc", expr=expr)),
        Turn("result", ans),
        Turn("assistant", ans),
    ]
    return VerifiableDSLTask(f"dsl_logic_{idx}", "logic", q, ans, expr, turns)


def _make_binding_problem(rng: random.Random, idx: int, varied: bool = False) -> VerifiableDSLTask:
    n1 = rng.randint(4, 30)
    p1 = rng.randint(5, 60)
    n2 = rng.randint(3, 25)
    p2 = rng.randint(6, 50)
    disc = rng.choice([5, 10, 15, 20])
    tax = rng.choice([7, 8, 10, 15, 19])
    expr = f"let sub = {n1}*{p1} + {n2}*{p2}; let net = sub * (1 - {disc}/100); round(net * (1 + {tax}/100), 2)"
    ans = safe_dsl(expr)
    if not varied:
        q = (
            f"A lab purchases {n1} sensors at ${p1} each and {n2} cables at ${p2} each. "
            f"After a {disc}% discount, a {tax}% tax is applied. What is the final cost?"
        )
        final = f"The final cost is ${ans}."
    else:
        it1, it2 = rng.choice((("sensors", "cables"), ("chairs", "lamps"), ("notebooks", "binders"), ("meals", "drinks")))
        q = rng.choice(
            (
                f"A team orders {n1} {it1} at ${p1} each and {n2} {it2} at ${p2} each. With a {disc}% discount followed by {tax}% tax, what is the total?",
                f"Calculate the total price for {n1} {it1} (${p1} each) + {n2} {it2} (${p2} each), minus {disc}% off, plus {tax}% tax.",
                f"Suppose you pick up {n1} {it1} costing ${p1} apiece and {n2} {it2} costing ${p2} apiece. You get {disc}% off before paying {tax}% sales tax. How much do you pay?",
            )
        )
        final = rng.choice((f"The final cost is ${ans}.", f"After the {disc}% discount and {tax}% tax, the total is ${ans}."))
    think = f"bind: n1={n1}, p1={p1}, n2={n2}, p2={p2}, disc={disc}%, tax={tax}%\nCompute subtotal -> discounted -> taxed."
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", think),
        Turn("call", format_tool_call("calc", expr=expr)),
        Turn("result", ans),
        Turn("assistant", final),
    ]
    return VerifiableDSLTask(f"dsl_bind_{idx}", "bindings", q, ans, expr, turns)


def _make_pipeline_problem(rng: random.Random, idx: int, varied: bool = False) -> VerifiableDSLTask:
    kind = rng.choice(["sum_sq", "filter_div", "factorial", "mean_list"])
    if kind == "sum_sq":
        lo = rng.randint(1, 5)
        hi = rng.randint(lo + 4, 25)
        expr = f"{lo}..{hi} |> map(x -> x^2) |> sum"
        q = (
            rng.choice(
                (
                    f"What is the sum of squares of all integers from {lo} to {hi} inclusive?",
                    f"Square every integer between {lo} and {hi} (inclusive) and add them up.",
                    f"Sum x^2 for x = {lo}..{hi}.",
                )
            )
            if varied
            else f"What is the sum of squares of all integers from {lo} to {hi} inclusive?"
        )
        think = f"Map x -> x^2 over {lo}..{hi} and sum."
    elif kind == "filter_div":
        hi = rng.randint(20, 120)
        d = rng.choice([3, 4, 5, 6, 7])
        expr = f"1..{hi} |> filter(x -> x % {d} == 0) |> sum"
        q = (
            rng.choice(
                (
                    f"Find the sum of all integers from 1 to {hi} that are divisible by {d}.",
                    f"Add together all multiples of {d} between 1 and {hi}.",
                    f"What do all integers up to {hi} divisible by {d} sum to?",
                )
            )
            if varied
            else f"Find the sum of all integers from 1 to {hi} that are divisible by {d}."
        )
        think = f"Filter multiples of {d} in 1..{hi} and sum."
    elif kind == "factorial":
        n = rng.randint(5, 12)
        expr = f"let f(n) = if(n <= 1, 1, n * f(n - 1)); f({n})"
        q = (
            rng.choice(
                (
                    f"Compute {n}! (the factorial of {n}).",
                    f"What is the value of {n} factorial?",
                    f"Calculate {n}!.",
                )
            )
            if varied
            else f"Compute {n}! (the factorial of {n})."
        )
        think = f"Define recursive factorial f(n) and evaluate f({n})."
    else:
        vals = [rng.randint(10, 99) for _ in range(rng.randint(4, 7))]
        arr = "[" + ", ".join(str(v) for v in vals) + "]"
        expr = f"round({arr} |> mean, 2)"
        vstr = ", ".join(str(v) for v in vals)
        q = (
            rng.choice(
                (
                    f"What is the arithmetic mean of {vstr} (rounded to 2 decimals)?",
                    f"Calculate the average of these numbers to 2 decimal places: {vstr}.",
                    f"Find the mean of [{vstr}].",
                )
            )
            if varied
            else f"What is the arithmetic mean of {vstr} (rounded to 2 decimals)?"
        )
        think = "Pipe list into mean and round to 2 decimals."

    ans = safe_dsl(expr)
    final = rng.choice((f"The result is {ans}.", f"Evaluating that gives {ans}.")) if varied else f"The result is {ans}."
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", think),
        Turn("call", format_tool_call("calc", expr=expr)),
        Turn("result", ans),
        Turn("assistant", final),
    ]
    return VerifiableDSLTask(f"dsl_pipe_{idx}", "pipelines", q, ans, expr, turns)


def _make_symbolic_problem(rng: random.Random, idx: int, varied: bool = False) -> VerifiableDSLTask:
    kind = rng.choice(["linear", "quadratic", "system", "diff", "def_int", "factor"])
    if kind == "linear":
        a = rng.randint(2, 12)
        x_val = rng.randint(-15, 25)
        b = rng.randint(1, 30)
        c = a * x_val + b
        expr = f"solve({a}*x + {b} = {c}, x)"
        q = (
            rng.choice((f"Solve for x: {a}x + {b} = {c}.", f"What value of x satisfies {a}*x + {b} = {c}?"))
            if varied
            else f"Solve for x: {a}x + {b} = {c}."
        )
        think = "Solve linear equation symbolically with solve()."
    elif kind == "quadratic":
        r1 = rng.randint(-6, 6)
        r2 = rng.randint(-6, 6)
        while r2 == r1:
            r2 = rng.randint(-6, 6)
        b = -(r1 + r2)
        c = r1 * r2
        expr = f"solve(x^2 + ({b})*x + ({c}) = 0, x)"
        q = f"Find all real solutions x to x^2 + ({b})x + ({c}) = 0."
        think = "Solve quadratic equation via solve()."
    elif kind == "system":
        xv = rng.randint(1, 15)
        yv = rng.randint(1, 15)
        expr = f"solve([x + y = {xv + yv}, x - y = {xv - yv}], [x, y])"
        q = f"Solve the system: x + y = {xv + yv} and x - y = {xv - yv}."
        think = "Solve 2-variable linear system via solve()."
    elif kind == "diff":
        a = rng.randint(2, 9)
        b = rng.randint(1, 9)
        c = rng.randint(1, 12)
        expr = f"diff({a}*x^3 + {b}*x^2 + {c}*x, x)"
        q = (
            rng.choice(
                (
                    f"What is the derivative of {a}x^3 + {b}x^2 + {c}x with respect to x?",
                    f"Differentiate {a}x^3 + {b}x^2 + {c}x with respect to x.",
                )
            )
            if varied
            else f"What is the derivative of {a}x^3 + {b}x^2 + {c}x with respect to x?"
        )
        think = "Differentiate polynomial with diff()."
    elif kind == "def_int":
        a = rng.choice([2, 3, 6])
        hi = rng.randint(2, 6)
        expr = f"int({a}*x^2, x, 0, {hi})"
        q = f"Evaluate the definite integral of {a}x^2 dx from 0 to {hi}."
        think = "Compute definite integral with int()."
    else:
        r = rng.randint(2, 12)
        expr = f"factor(x^2 - {r * r})"
        q = f"Factor the polynomial x^2 - {r * r}."
        think = "Factor expression via factor()."

    ans = safe_dsl(expr)
    final = rng.choice((f"The result is {ans}.", f"The answer is {ans}.")) if varied else f"The result is {ans}."
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", think),
        Turn("call", format_tool_call("calc", expr=expr)),
        Turn("result", ans),
        Turn("assistant", final),
    ]
    return VerifiableDSLTask(f"dsl_sym_{idx}", "symbolic", q, ans, expr, turns)


def generate_dsl_tasks(n_tasks: int, *, seed: int = 2026, varied: bool = False) -> list[VerifiableDSLTask]:
    """Generate a balanced 4-level curriculum of ToolExecutor-verified pyrenoia-DSL trajectories."""
    rng = random.Random(seed)
    makers = (_make_logic_dsl, _make_binding_problem, _make_pipeline_problem, _make_symbolic_problem)
    tasks = [makers[i % len(makers)](rng, i, varied=varied) for i in range(n_tasks)]
    rng.shuffle(tasks)
    return tasks
