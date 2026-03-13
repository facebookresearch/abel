<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->
<!-- All rights reserved. -->

# How to add a new evaluation

Example: we'd like to add ProofNet:

You need to have the repo available such that `lake build` builds all files.
Make a fork in case the official repo has a wrong `lakefile.lean`.

```
git clone git@github.com:rahul3613/ProofNet-lean4.git
lake +leanprover/lean4:nightly-2024-04-24 new proofnet math
cd proofnet
rm Proofnet/Basic.lean
cp -r ~/ProofNet-lean4/formal/* Proofnet
```

Put something like
```
require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git"@"29dcec074de168ac2bf835a77ef68bbe069194c5"

@[default_target]
lean_lib «Proofnet» where
  globs := #[.submodules `Proofnet]
```
at the end of `lakefile.lean`.
The `mathlib` line fixes the LeanDojo v10 mathlib commit we're on at the moment.
The `globs` line removes the need to import everything in `Proofnet.lean`.

Remove the `import` in `Proofnet.lean`.

Run
```
lake env update
```
to get the Lean4 corresponding to the Mathlib commit.

Run
```
lake build
```
to compile. Fix errors manually (have fun!).

Then run something like `scripts/add_benchmark.py` **from a separate Python env that has LeanDojo installed** (`pip install lean-dojo`).
(You can copy it and run from a notebook to debug step by step.)

This puts the traced version of the repo into `~/.cache`.


## Add new training data
Follow the steps above, then reformat the traced tactics with the [following script](../scripts/format_train_data.py).