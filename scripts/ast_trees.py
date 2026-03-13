# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import json
from dataclasses import dataclass
import os
import subprocess
import fire


@dataclass
class Tree:
    value: str
    children: list["Tree"]


def pre_process_ast(file_path: str) -> list[dict]:
    with open(file_path, "r") as file:
        data = json.load(file)
    theorems_coms = []
    theorems_pre_coms = [
        el
        for el in data["commands"]
        if "kind" in el.keys() and el["kind"] == "Lean.Parser.Command.declaration"
    ]
    for decl in theorems_pre_coms:
        if "args" not in decl.keys():
            raise RuntimeError("args not found, should not happen")
        theorems_coms.extend(
            [
                el
                for el in decl["args"]
                if "kind" in el.keys() and el["kind"] == "Lean.Parser.Command.theorem"
            ]
        )
    theorems_name_list = [el["args"][1] for el in theorems_coms]
    theorems_proof_list = [el["args"][3]["args"][1] for el in theorems_coms]
    theorems_tactic_root_list = []
    for el in theorems_proof_list:
        if el["kind"] == "Lean.Parser.Term.sorry":
            # If only "sorry" is used, with no "by"
            theorems_tactic_root_list.append(el["args"][0])
        else:
            # Sketch
            theorems_tactic_root_list.append(el["args"][1])
    return theorems_name_list, theorems_tactic_root_list


def _unpack_all(node: dict, tactic_node_str: list, children_tac: list):
    if isinstance(node, list):
        if len(node) == 1 and isinstance(node[0], list):
            node = node[0]
        for new_node in node:
            _unpack_all(new_node, tactic_node_str, children_tac)
        return
    if isinstance(node, str) and node == "missing":
        raise RuntimeError("sketch didn't compile in Lean")

    assert isinstance(node,dict), node

    if "kind" in node.keys() and node["kind"] in {"Lean.Parser.Tactic.tacticSeq1Indented","Lean.Parser.Tactic.inductionAlts","Lean.calcSteps"}:
        children_tac.append(node)
        return
    if "val" in node.keys():
        assert "info" in node.keys()
        tactic_node_str.append(node["info"]["leading"]+node["val"]+node["info"]["trailing"])
    if "args" in node.keys():
        for child in node["args"]:
            _unpack_all(child, tactic_node_str, children_tac)
    return


def unpack_all(node: dict):
    children_pre_tac = []
    tactic_node_str = []
    _unpack_all(node, tactic_node_str, children_pre_tac)
    children_tac = []
    for child in children_pre_tac:
        assert child["kind"] in {"Lean.Parser.Tactic.tacticSeq1Indented","Lean.Parser.Tactic.inductionAlts","Lean.calcSteps"}
        assert isinstance(child["args"],list)
        if child["kind"] =="Lean.calcSteps":
            assert len(child["args"]) == 2, child["kind"]
            assert isinstance(child["args"][1],list), child["args"][1]
            to_append = [child["args"][0]]
            to_append.extend(child["args"][1])
            children_tac.append(to_append)
        else:
            children_tac.append(child["args"])
        assert isinstance(children_tac,list)

    return "".join(tactic_node_str), children_tac


def convert(node) -> Tree:
    if isinstance(node, list):
        list_children = []
        for elem in node:
            new_tree = convert(elem)
            if new_tree.value != "" or len(new_tree.children) > 0:
                # Maybe not needed anymore - might all fall in this case
                list_children.append(new_tree)
        return Tree("", list_children)

    value, children = unpack_all(node)
    return Tree(value, [convert(c) for c in children])


def flatten_tree(tree: Tree) -> list[Tree]:
    """
    Convert a tree in a list of nodes, keeping the hierarchy.
    """
    new_children = []
    for child in tree.children:
        flat_child = flatten_tree(child)
        while len(flat_child) == 1 and isinstance(flat_child[0], list):
            flat_child = flat_child[0]
        new_children.append(flatten_tree(child))
    if len(new_children) == 1 and isinstance(new_children[0], list):
        new_children = new_children[0]
    if tree.value == "":
        return new_children
    else:
        return [Tree(tree.value, new_children)]


def convert_for_render(tree: Tree):
    if isinstance(tree, list) and len(tree) == 1 and isinstance(tree[0], Tree):
        return convert_for_render(tree[0])
    elif isinstance(tree, list):
        return [convert_for_render(c) for c in tree]
    if len(tree.children) > 0:
        new_children = []
        for c in tree.children:
            new_children.extend(convert_for_render(c))
        return [tree.value, new_children]
    return [tree.value]


def run_ast_export(
    ast_path: str,
    lean_folder_path: str,
):
    old_dir = os.getcwd()
    os.chdir(ast_path)
    for filename in os.listdir(lean_folder_path):
        if filename.endswith(".lean"):
            # file_path = os.path.join(lean_folder_path, filename)
            command = f"lake exe ast-export --one {filename[:-5]}"
            subprocess.run(command, shell=True, check=True, capture_output=True)
    os.chdir(old_dir)


def extract_proof_main(path: str):
    print(f"Exporting from {path}")
    _, theorems_proofs = pre_process_ast(path)

    list_proofs = []
    for el in theorems_proofs:
        try:
            new_thm = convert(el)
            tree_thm = flatten_tree(new_thm)
            list_proofs.append(tree_thm)
        except RuntimeError as e:
            print(f"Error +=1 with {e}")
    print(
        f"In file {path}, found {len(theorems_proofs)} theorems, converted {len(list_proofs)} theorems"
    )
    return list_proofs


def extract_all_proofs(folder_path: str):
    total_list_proofs = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".out.json"):
            file_path = os.path.join(folder_path, filename)
            list_proofs = extract_proof_main(file_path)
            total_list_proofs.extend(list_proofs)

    print(f"Converted a total of {len(total_list_proofs)} from {folder_path}")


def main(
    run_export: bool = False,
    folderpath: str = "",
    root_ast_export_folder: str = "",
):
    """Extract proof trees from AST exports.

    Args:
        run_export: Whether to run the AST export step first
        folderpath: Path to folder containing .out.json files
        root_ast_export_folder: Path to AST export folder (required if run_export=True)
    """
    if not folderpath:
        raise ValueError("folderpath is required")
    if run_export:
        if not root_ast_export_folder:
            raise ValueError("root_ast_export_folder is required when run_export=True")
        run_ast_export(root_ast_export_folder, root_ast_export_folder)
    extract_all_proofs(folderpath)


if __name__ == "__main__":
    # python -m scripts.ast_trees
    fire.Fire(main)