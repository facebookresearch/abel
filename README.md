<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->
<!-- All rights reserved. -->

# ABEL: Sample Efficient Online Reinforcement Learning for Neural Theorem Proving

This repository contains the archival release of the code for the paper:

**ABEL: Sample Efficient Online Reinforcement Learning for Neural Theorem Proving**
Fabian Gloeckle, Jannis Limperg, Gabriel Synnaeve, Amaury Hayat
*The 4th Workshop on Mathematical Reasoning and AI at NeurIPS'24*

📄 [Paper on OpenReview](https://openreview.net/forum?id=kk3mSjVCUO)

## Citation

```bibtex
@inproceedings{
gloeckle2024abel,
title={{ABEL}: Sample Efficient Online Reinforcement Learning for Neural Theorem Proving},
author={Fabian Gloeckle and Jannis Limperg and Gabriel Synnaeve and Amaury Hayat},
booktitle={The 4th Workshop on Mathematical Reasoning and AI at NeurIPS'24},
year={2024},
url={https://openreview.net/forum?id=kk3mSjVCUO}
}
```

## Setup

**Path configuration:** See [`xlean/config.py`](xlean/config.py) for setting up data, checkpoint, and tokenizer paths.

## Dependencies

This codebase was developed with internal Meta infrastructure and requires some adaptation to run with open-source alternatives. In particular, you will need to replace the following internal dependencies:

### Inference (`xlean.fastgen` / `xlean.codegen.xlformers.fastgen`)

The code expects a fast LLM inference library. You can use:
- [fastgen](https://github.com/facebookresearch/fastgen) - Facebook Research's fast generation library
- [vLLM](https://github.com/vllm-project/vllm) - High-throughput LLM serving
- [SGLang](https://github.com/sgl-project/sglang) - Fast serving framework

### Training (`xlean.codegen.xlformers`)

The code expects an LLM training framework. You can use:
- [Lingua](https://github.com/facebookresearch/lingua) - Facebook Research's LLM training codebase
- [TRL](https://github.com/huggingface/trl) - Hugging Face's Transformer Reinforcement Learning library
- [torchtune](https://github.com/pytorch/torchtune) - PyTorch native fine-tuning library

### Setup Notes

Some tinkering will be required to adapt the import paths and APIs to your chosen libraries. The main integration points are:
- Model loading and checkpoint management
- Tokenizer interfaces
- Distributed training utilities (SLURM integration)
- Online generation during RL training

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).

See [LICENSE](LICENSE) for details.