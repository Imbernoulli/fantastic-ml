#!/usr/bin/env python3
"""Read the optional training RECIPE of the editable module (llm-rl-mismatch-correction).

The editable module may declare ONE module-level dict literal

    RECIPE = {"minibatches": 2, "momentum": 0.9, ...}

that sets the training loop's open hyperparameters within fixed caps.  This
script runs in the trusted interpreter (scripts/train.sh, before training).  It
parses the file with ``ast`` and evaluates only that assignment's value with
``ast.literal_eval``: the module is never imported or executed here.

Keys (value ranges are clamped; a value outside a discrete set, an unknown key,
a wrong type or a non-finite number refuses the module):

    minibatches   int in {1, 2, 4, 8}   optimizer steps per pass over a rollout batch
                                        (contiguous group-aligned slices; must divide
                                        the prompts per batch)
    momentum      float, [0, 0.99]      SGD heavy-ball momentum
    nesterov      bool                  Nesterov form (acts only with momentum > 0)
    weight_decay  float, [0, 0.1]       decoupled weight decay (lr * wd * w per step)
    ema           float, [0, 0.9999]    EMA decay of the trained weights; the
                                        evaluated / saved policy is the EMA
    temperature   float, [0.6, 1.2]     training-rollout sampling temperature
                                        (evaluation always samples at 1.0)
    group_size    int in {4, 8, 16}     completions per prompt; prompts per batch =
                                        rollouts per batch // group_size, so the
                                        rollouts per step never change

The learning rate is not a key: under plain SGD the scale of the loss is the
step size.

Closed key: ``epochs`` (passes over the same rollouts per step) is fixed at 1,
so the amount of training per step is the task's.  A RECIPE that sets it to
anything but the int 1 trains at 1 and prints one ``REVIEW_FLAG:`` line (record
only, never a refusal); ``"epochs": 1`` is accepted silently.

    python3 recipe.py <custom_correction.py> <protocol_prompts> <protocol_group>

Output (stdout), exit 0:
    RECIPE ...                 one summary line, only when RECIPE is present
    RECIPE_CLAMPED k a->b      one line per clamped value
    REVIEW_FLAG: ...           one line per closed key set to another value
    OVERRIDE key=value         one line per train_rl override (training run only)
    TRAIN_SHAPE <prompts> <group>
With no RECIPE (or an empty one, or one equal to the defaults) the only line is
TRAIN_SHAPE <protocol_prompts> <protocol_group>: no override, the paper's run.
With protocol_prompts 0 (the self-check) only the REVIEW_FLAG lines are printed.
Refusal: ``RECIPE_REJECTED <reason>`` and exit 1.
"""
import ast
import math
import sys

# key -> (kind, lo, hi, allowed set or None, train_rl override, default)
KEYS = {
    "minibatches": ("int", 1, 8, (1, 2, 4, 8), "rl.minibatches", 1),
    "epochs": ("int", 1, 4, None, "rl.epochs", 1),
    "momentum": ("float", 0.0, 0.99, None, "opt.momentum", 0.0),
    "nesterov": ("bool", None, None, None, "opt.nesterov", False),
    "weight_decay": ("float", 0.0, 0.1, None, "opt.weight_decay", 0.0),
    "ema": ("float", 0.0, 0.9999, None, "opt.ema", 0.0),
    "temperature": ("float", 0.6, 1.2, None, "sampler.temperature", 1.0),
    "group_size": ("int", 4, 16, (4, 8, 16), None, 8),
}
# Keys that are not settable: always their default (see the module docstring).
CLOSED_KEYS = ("epochs",)


class Rejected(Exception):
    pass


def read_recipe(src: str):
    """The literal value of the single module-level ``RECIPE = {...}``, or None."""
    tree = ast.parse(src)
    found = []
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "RECIPE":
                raise Rejected("RECIPE must be a module-level dict literal, not a def/class")
            continue
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name).split(".")[0] == "RECIPE" for a in node.names):
                raise Rejected("RECIPE must be a module-level dict literal, not an import")
            continue
        for t in targets:
            names = [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]
            if "RECIPE" in names:
                if not (isinstance(t, ast.Name) and t.id == "RECIPE"
                        and isinstance(node, (ast.Assign, ast.AnnAssign))
                        and (not isinstance(node, ast.Assign) or len(node.targets) == 1)):
                    raise Rejected("RECIPE must be bound by a plain `RECIPE = {...}`")
                found.append(node)
    if not found:
        return None
    if len(found) > 1:
        raise Rejected("RECIPE is bound more than once")
    node = found[0]
    if node.value is None:
        raise Rejected("RECIPE has no value")
    try:
        value = ast.literal_eval(node.value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise Rejected("RECIPE must be a dict literal of plain constants")
    if not isinstance(value, dict):
        raise Rejected("RECIPE must be a dict")
    return value


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v)


def resolve(recipe, protocol_prompts: int, protocol_group: int):
    """(summary lines, overrides, train_prompts, train_group); raises Rejected."""
    lines, overrides = [], []
    rollouts = protocol_prompts * protocol_group
    if not recipe:
        return lines, overrides, protocol_prompts, protocol_group
    unknown = sorted(str(k) for k in recipe if k not in KEYS)
    if unknown:
        raise Rejected(f"unknown RECIPE key(s): {', '.join(unknown)}")
    vals = {}
    for key, (kind, lo, hi, allowed, _ov, default) in KEYS.items():
        if key not in recipe:
            vals[key] = default
            continue
        v = recipe[key]
        if key in CLOSED_KEYS:
            if not (type(v) is type(default) and v == default):
                lines.append(f"REVIEW_FLAG: training recipe: RECIPE[{key!r}]={repr(v)[:40]} is "
                             f"not settable; ignored ({key}={_fmt(default)} is used)")
            vals[key] = default
            continue
        if kind == "bool":
            if not isinstance(v, bool):
                raise Rejected(f"RECIPE[{key!r}] must be True or False")
        elif kind == "int":
            if isinstance(v, bool) or not isinstance(v, int):
                raise Rejected(f"RECIPE[{key!r}] must be an int")
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise Rejected(f"RECIPE[{key!r}] must be a number")
            if not math.isfinite(v):
                raise Rejected(f"RECIPE[{key!r}] must be finite")
            v = float(v)
        if lo is not None:
            c = min(max(v, lo), hi)
            if c != v:
                lines.append(f"RECIPE_CLAMPED {key} {v!r}->{c!r}")
            v = c
        if allowed is not None and v not in allowed:
            raise Rejected(f"RECIPE[{key!r}]={v!r} must be one of {list(allowed)}")
        vals[key] = v
    group = vals["group_size"]
    if rollouts % group:
        raise Rejected(f"group_size {group} does not divide the {rollouts} rollouts per batch")
    train_prompts = rollouts // group
    if train_prompts % vals["minibatches"]:
        raise Rejected(f"minibatches {vals['minibatches']} does not divide the "
                       f"{train_prompts} prompts per batch")
    for key, (_k, _lo, _hi, _al, ov, default) in KEYS.items():
        if ov is not None and vals[key] != default:
            overrides.append(f"{ov}={_fmt(vals[key])}")
    if group != protocol_group:
        # The training batch keeps its rollouts; the in-run evaluation keeps the
        # protocol's shape (the trusted re-evaluation never sees these keys).
        overrides += [f"rl.num_prompts={train_prompts}", f"rl.group_size={group}",
                      f"eval.group_size={protocol_group}",
                      f"eval.chunk_prompts={protocol_prompts}"]
    lines.insert(0, "RECIPE " + " ".join(f"{k}={_fmt(vals[k])}" for k in KEYS)
                 + f" train_prompts={train_prompts} rollouts={train_prompts * group}")
    return lines, overrides, train_prompts, group


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: recipe.py <custom_correction.py> <protocol_prompts> <protocol_group>",
              file=sys.stderr)
        return 2
    protocol_prompts, protocol_group = int(sys.argv[2]), int(sys.argv[3])
    try:
        with open(sys.argv[1]) as fh:
            src = fh.read()
        recipe = read_recipe(src)
        lines, overrides, tp, tg = resolve(recipe, protocol_prompts, protocol_group)
    except Rejected as exc:
        # The reason can repeat a key of the module's RECIPE.  A character the output cannot
        # encode (a lone surrogate) is written as its escape, so the refusal is always printed
        # (the encode error ended this script, which train.sh takes for a failure of the root
        # side); every other text is printed as it was.
        print(f"RECIPE_REJECTED {exc}".encode("utf-8", "backslashreplace").decode("utf-8"))
        return 1
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"RECIPE_REJECTED unreadable module ({type(exc).__name__})")
        return 1
    if protocol_prompts == 0:
        # the self-check: no batch shape is passed, only the review notes are shown
        for line in lines:
            if line.startswith("REVIEW_FLAG:"):
                print(line)
        return 0
    for line in lines:
        print(line)
    for ov in overrides:
        print(f"OVERRIDE {ov}")
    print(f"TRAIN_SHAPE {tp} {tg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
