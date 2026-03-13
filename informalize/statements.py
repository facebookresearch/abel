# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
from informalize.fewshot import FEWSHOT
from openai import OpenAI
import pandas as pd
from tqdm import tqdm  # for progress bar
import subprocess
import os

os.environ["OPENAI_API_KEY"] = "your-api-key-here"

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def predict(message, history, system):
    history_openai_format = []
    history_openai_format.append({"role": "system", "content": system})
    for human, assistant in history:
        history_openai_format.append({"role": "user", "content": human})
        history_openai_format.append({"role": "assistant", "content": assistant})
    history_openai_format.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model="gpt-4o",
        seed=30,
        messages=history_openai_format,
        temperature=0.2,
        stream=False,
    )

    return response.choices[0].message.content


def test_latex(latex):
    complete_latex = rf"""\documentclass{{article}}
\usepackage{{amsmath}}
\usepackage{{amsthm}}
\usepackage{{amssymb}}
\newtheorem{{theorem}}{{Theorem}}
\begin{{document}}
{latex}
\end{{document}}"""

    print("Trying to compile the following LaTeX:\n")
    print(complete_latex, "\n")

    try:
        with open("temp.tex", "w") as f:
            f.write(complete_latex)

        subprocess.check_output(["tectonic", "temp.tex"], stderr=subprocess.STDOUT)

        # If no error is raised, the LaTeX is good

        return True
    except subprocess.CalledProcessError:
        # If an error is raised, the LaTeX is not good
        return False
    finally:
        # Remove the temporary files
        for ext in ["aux", "log", "tex"]:
            try:
                os.remove(f"temp.{ext}")
            except OSError:
                pass


def write_txt_file(filename):
    # Writing the text files with the examples
    with open(filename, "w") as file:
        for i in range(0, len(theorems)):
            file.write("Lean theorem:\n")
            file.write(theorems.iloc[i]["Lean"] + "\n")
            file.write("-----------------------------------\n")
            file.write("-----------------------------------\n")
            file.write("Our Natural language translation:\n")
            file.write(theorems.iloc[i]["our NL prompt"] + "\n")
            file.write("-----------------------------------\n")
            file.write("MMA natural language equivalence:\n")
            file.write(theorems.iloc[i]["MMA NL"] + "\n")
            file.write("-----------------------------------\n")
            file.write("The LaTeX compile? ")
            file.write(str(theorems.iloc[i]["is good latex"]) + "\n")
            file.write("-----------------------------------\n")
            file.write("###################################\n")


if __name__ == "__main__":
    tqdm.pandas()

    jsonl_path = "../data/lean_informalisation.jsonl"

    if os.path.exists(jsonl_path):
        theorems = pd.read_json(jsonl_path, lines=True)

    else:
        # Load the MMA dataset
        theorems_path = "../data/mma/lean_test.jsonl"
        theorems = pd.read_json(theorems_path, nrows=100, lines=True)
        theorems.columns = ["MMA NL", "Lean"]  # renaming the columns

        # Cleaning the MMA NL column
        theorems["MMA NL"] = theorems["MMA NL"].str.replace(
            "Statement in natural language:\n", ""
        )
        theorems["MMA NL"] = theorems["MMA NL"].str.replace(
            "Translate the statement in natural language to Lean:", ""
        )
        # Creating new column for our results
        theorems["our NL prompt"] = ""

    prompt = """Give the equivalent of a Lean theorem in natural language with Latex formatting. Write in the style of
    graduate-level mathematical textbooks. Take into account the part of mathlib4 in which this theorem is defined.
    Take into account the type of the objects and be very specific (as in a graduate textbook).
    Feel free to use mathematical symbols, but only use standard Latex mathematical symbols ('\in', '\subset', '\lim', etc.),
    not Lean specific ones. For Lean-specific notations, replace them with their meaning in English,
    e.g. '\{0,...,m-1\}' for the symbol 'Fin(m)' or 'order of E' for 'E.order'.
    Respond only with the theorem environment in Latex. Do not give the proof.
    """

    # Translating the Lean statements to natural language
    theorems.loc[:99, "our NL prompt"] = theorems.loc[:99, "Lean"].progress_apply(
        lambda x: predict(x, FEWSHOT, prompt)
    )

    # LaTeX compilation test
    theorems["is good latex"] = ""
    theorems.loc[:99, "is good latex"] = theorems.loc[:99, "our NL prompt"].apply(
        test_latex
    )

    # Saving the results in a jsonl file
    theorems.to_json(jsonl_path, orient="records", lines=True)

    # Creating a text file with the examples
    write_txt_file("../data/autoformalisation_gpt-4o.txt")