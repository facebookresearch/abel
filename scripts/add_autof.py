# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import json
from pathlib import Path
import re
import fire

LATEX_TEMPLATE = """\\paragraph{{Problem {name}}} {problem}
Answer: {answer}
\\begin{{proof}}
{solution}
\\end{{proof}}"""

def find_first_line_starting_with(text, s):
    lines = text.splitlines()
    for line_number, line in enumerate(lines, start=1):
        if line.startswith(s):
            return line_number
    return -1

def add_autof(problems_file: str, repo_file: str, output_file: str):

    with open(problems_file) as f:
        ds = [json.loads(line) for line in f]

    with open(repo_file) as f:
        text = f.read()

    probs = []

    pattern = r"theorem(.*?):=\s*by"
    matches = re.findall(pattern, text, re.DOTALL)
    for match in matches:
        m = match.strip()
        idx = int(m.split()[0][7:]) - 1
        d = ds[idx]
        d["lean_statement"] = "theorem " + m
        d["full_name"] = f"problem{idx+1}"
        d["name"] = idx + 1
        d["latex"] = LATEX_TEMPLATE.format(**d)
        del d["name"]
        d["file_path"] = Path(repo_file).name
        d["start"] = (find_first_line_starting_with(text, f"theorem problem{idx+1}"), 1)
        probs.append(d)

    with open(output_file, "w") as f:
        f.write("\n".join(json.dumps(d) for d in probs) + "\n")

    print(f"Wrote {len(probs)} autof tasks to {output_file}")


if __name__ == '__main__':
    fire.Fire(add_autof)