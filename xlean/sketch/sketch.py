# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from functools import wraps
import json
import random
import re
from pathlib import Path
from typing import Callable

PRE_PROMPT = "I'm translating proofs to Lean4. Can you help me by providing a proof “skeleton” with `sorry` holes left for me to fill? The proof skeleton should contain all steps from the source proof, add intermediary steps that will be needed for a successful Lean4 formalization but should not attempt to fill in the proof for the subgoals – please leave them to me by putting `sorry`."

POST_PROMPT = """Now please help me for this proof I am currently working on:

Source proof:
{latex}

Lean4 proof sketch:
```
{lean_statement} := by
```

Remember that in Lean4, tactic lines are not ended by commas, some identifiers are capitalized compared to Lean3 and indentation generally structures the proof as opposed to curly braces. In `calc` tactics, Lean4 uses underscores `_` where Lean3 used triple dots `...` and `:= by tactic` where Lean3 used `: by tactic`.

Write a Lean4 proof sketch that reflects all the important proof steps from the source proof. Add intermediary `have` statements as needed. DO NOT attempt to prove the subgoals – keep them open by putting `sorry`.
Include the theorem statement in your answer and enclose the Lean4 code in triple backticks please. Assume that all `import` statements are already in place.
"""
# Please do not break the types of long `have` statements into several lines -- keep `have identifier : type :=` in one single (long) line.

SAMPLE = """Example:

Source proof:
{latex}

Lean4 proof sketch:
```
{sketch}
```
{comment}"""


def get_statement(content: str, line: int, col: int) -> str:
    line, col = line - 1, col - 1
    lines = content.splitlines(keepends=True)
    first_line = lines[line][col:]
    text = "".join([first_line] + lines[line + 1 :])
    return text.split(":=")[0]


def make_fewshot_prompt(repo_dir: str, ex: dict[str, str]) -> tuple[str, list[int]]:
    with (Path(__file__).parent / "sketch_fewshot.jsonl").open() as f:
        ds = [json.loads(line) for line in f]

    # favor shorter fewshot prompts
    # n = random.choices([list(range(1, 6 + 1))], weights=[3, 2, 1, 1, 1, 1], k=1)[0]
    n = random.randint(1, 6)
    sample_ids = random.sample(range(len(ds)), n)
    samples = [ds[i] for i in sample_ids]
    fewshot = "\n\n".join(SAMPLE.format(**d) for d in samples)
    content = (Path(repo_dir) / ex["file_path"]).read_text()
    ex["lean_statement"] = get_statement(content, ex["start"][0], ex["start"][1])
    post = POST_PROMPT.format(**ex)
    return f"{PRE_PROMPT}\n\n{fewshot}\n\n{post}", sample_ids


def extract_first_code(text: str) -> str | None:
    pattern = r"```(.*?)```"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1) if match else None


def extract_proof(code: str) -> str | None:
    pattern = r":=\s*by(.*)"
    match = re.search(pattern, code, re.DOTALL)
    return match.group(1) if match else None


def remove_comments(code: str) -> str:
    lines = [line.split("--")[0].rstrip() for line in code.splitlines()]
    return "\n".join(line for line in lines if line)


def postprocess(code: str, extract: bool = False) -> list:
    if extract:
        code = extract_first_code(code)
        if code is None:
            return None
        code = extract_proof(code)
    code = remove_comments(code)
    tree = parse_tree(code)
    tree = merge_calc(tree)
    tree = fix_fun_indentation(tree)
    tree = to_tactic(tree)
    tree = term_have_to_obtain(tree)
    tree = normalize_have(tree)
    tree = replace_sorry_tree(tree)
    return tree
    # code = linearize(code)
    # code = normalize_sorry(code)
    # return replace_sorry(code)


def indentation(s: str) -> int:
    return len(s) - len(s.lstrip())


def parse_tree(s: str) -> list:
    # format:
    # node = [data, *children]
    # tree = [*children_of_root]
    # tree(node) := [node]
    # node(tree) := [""] + tree  # remove dummy root later
    lines = s.splitlines()
    root = []
    stack = [(root, -1)]  # (current node, indentation level)
    for line in lines:
        ind = indentation(line)
        # find parent
        while stack and stack[-1][1] >= ind:
            stack.pop()
        new_node = [line.lstrip()]
        stack[-1][0].append(new_node)
        stack.append((new_node, ind))
    return root


def render_tree(tree: list, level: int = 0) -> str:
    result = []
    for node in tree:
        result.append("  " * level + node[0])
        if len(node) > 1:
            result.append(render_tree(node[1:], level + 1))
    return "\n".join(result)


def to_tree(func):
    """
    Turn a function defined for nodes to one defined for trees
    by adding and removing a virtual root.

    (Node: [cmd] + children)
    (Tree: list[node])
    """
    @wraps(func)
    def wrapper(tree: list) -> list:
        return func([""] + tree)[1:]
    return wrapper


def _merge_calc(node: list) -> list:
    cmd, children = node[0], node[1:]
    if cmd.startswith("calc"):
        # turn into one single tactic
        return [render_tree([node])]
    else:
        new_children = [_merge_calc(c) for c in children]
        return [cmd] + new_children


merge_calc = to_tree(_merge_calc)


def map_node(tree: list, fn: Callable[[str], str]) -> list:
    """
    Note: `fn("")` must be allowed.
    """
    def apply(node: list) -> list:
        cmd, children = node[0], node[1:]
        new_cmd = fn(cmd)
        new_children = [apply(c) for c in children]
        return [new_cmd] + new_children
    return apply([""] + tree)[1:]


def replace_sorry(s: str, count: int = 0) -> tuple[str, int]:
    # TODO: the current heuristic replaces every `sorry` that's not a `by sorry`
    # and not already an `exact sorry` by `exact ?mvar`
    # -- but there are more term `sorry`s that should be turned to `?mvar` only.
    result = ""
    i = 0
    while i < len(s):
        if s[i : i + 8] == "by sorry":
            # `by sorry` together is a term, so replace it by a term mvar
            result += f"?sorry_{count}"
            count += 1
            i += 8
        elif s[i : i + 5] == "sorry":
            if result[-3:] == ":= ":
                # ":= sorry" is a term
                result += f"?sorry_{count}"
            # otherwise, replace `exact sorry` and tactic `sorry` by `exact ?mvar`
            elif result[-6:] == "exact ":
                result += f"?sorry_{count}"
            else:
                result += f"exact ?sorry_{count}"
            count += 1
            i += 5
        else:
            result += s[i]
            i += 1
    return result, count


def _replace_sorry_tree(node: list, count: int = 0) -> tuple[list, int]:
    cmd, children = node[0], node[1:]
    new_cmd, count = replace_sorry(cmd, count)
    new_children = []
    for c in children:
        new_c, count = _replace_sorry_tree(c, count)
        new_children.append(new_c)
    return [new_cmd] + new_children, count


def replace_sorry_tree(tree: list) -> list:
    return _replace_sorry_tree([""] + tree)[0][1:]


def term_have_to_obtain(tree: list) -> list:
    """
    Turn term `have`s with pattern matching into `obtain` tactics, e.g.
    `have ⟨x, hx⟩ := H` => `obtain ⟨x, hx⟩ := H`
    """
    def fn(cmd: str) -> str:
        cmd = cmd.strip()
        if cmd.startswith("have ⟨") and "sorry" not in cmd:
            return cmd.replace("have ⟨", "obtain ⟨", 1)
        return cmd

    return map_node(tree, fn)


def _fix_fun_indentation(node: list) -> list:
    parent, children = node[0], node[1:]
    new_children = []
    funs = []  # open lambda stack
    for c in children:
        cmd = c[0].strip()
        if re.match(r"(fun|λ)\s+(\S+)\s+(=>|↦)", cmd) and not c[1:]:
            # incomplete lambda without children
            # push on stack, eat following siblings
            funs.append([cmd])
            if len(funs) >= 2:
                funs[-2].append(funs[-1])
        elif cmd.startswith("have") or cmd.startswith("let"):
            if funs:
                # part of the lambda term, gets eaten
                funs[-1].append(_fix_fun_indentation(c))
            else:
                new_children.append(_fix_fun_indentation(c))
        else:
            if funs:
                # term, close all previous lambdas
                funs[-1].append(c)
                new_children.append(funs[0])
                funs = []
            else:
                # any tac
                new_children.append(_fix_fun_indentation(c))

    return [parent] + new_children


fix_fun_indentation = to_tree(_fix_fun_indentation)


def _to_tactic(node: list, is_term: bool = False) -> list:
    """
    Turn all `fun` terms into `intro` + tactics.

    is_term: currently within a fun term?
    """
    cmd, children = node[0], node[1:]
    cmd = cmd.strip()
    if match := re.match(r"(fun|λ)\s+(\S+)\s+(=>|↦)", cmd):
        ident = match.group(2)
        new_cmd = f"intro {ident}"
        # recurse last child only
        if children:
            new_children = children[:-1] + [_to_tactic(children[-1], is_term=True)]
        else:
            new_children = []
        return [new_cmd] + new_children
    elif not children:
        if is_term:
            return [f"exact {cmd}"]
        else:
            return node
    else:
        # recurse
        return [cmd] + [_to_tactic(c, is_term=is_term) for c in children]


to_tactic = to_tree(_to_tactic)


def _normalize_have(node: list) -> list:
    cmd, children = node[0], node[1:]
    cmd = cmd.strip()
    if cmd.startswith("have"):
        # preprocess single-line to two-line
        if ":=" in cmd and not children:
            # split `:= X` into two lines
            cmd, children = cmd.split(":=")[0].strip() + ":=", [
                [cmd.split(":=")[1].strip()]
            ]

        if cmd.endswith(":= by") and children:
            cmd = cmd[:-5].strip()  # remove ":= by"

        elif cmd.endswith(":=") and len(children) == 1:
            cmd = cmd[:-2].strip()  # remove ":="
            child = children[0]
            child_cmd, child_children = child[0], child[1:]
            if child_cmd.strip() == "by":
                # move up everything one layer
                children = child_children
            else:
                if child_cmd.startswith("by "):
                    child_cmd = child_cmd[3:]
                else:
                    child_cmd = f"exact {child_cmd}"
                child = [child_cmd] + child_children
                children = [child]

    new_children = [_normalize_have(c) for c in children]
    return [cmd] + new_children


def normalize_have(tree: list) -> list:
    return _normalize_have([""] + tree)[1:]


def _tree_size(node: list) -> int:
    return 1 + sum(_tree_size(c) for c in node[1:])


def tree_size(tree: list) -> int:
    return sum(_tree_size(n) for n in tree)


# def remove_by(line: str, next_line: str) -> str:
#     line = line.rstrip()
#     pattern = r":= by$"
#     if line.startswith("have"):
#         return re.sub(pattern, "", line)
#     else:
#         return line


# def remove_trailing(line: str) -> str:
#     pattern = r":= by$"
#     if line.startswith("have"):
#         return re.sub(pattern, "", line)
#     else:
#         return line


# # TODO special treatment for `have` and `calc`
# def linearize(code: str) -> str:
#     lines = [remove_trailing(line).strip() for line in code.splitlines()]
#     return "\n".join(line for line in lines if line)


# def normalize_sorry(code: str) -> str:
#     lines = code.splitlines()
#     result = []
#     i = 0
#     while i < len(lines):
#         # unassigned `have` followed by `sorry`
#         if lines[i][:4] == "have" and not ":=" in lines[i] and i + 1 < len(lines) and lines[i+1] == "sorry":
#             result.append(f"{lines[i]} := sorry")
#             i += 2
#         else:
#             result.append(lines[i])
#             i += 1

#     return "\n".join(result)