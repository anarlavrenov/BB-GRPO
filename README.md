# BB-GRPO

Official implementation of the paper **"BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression"**.

Paper: [arXiv:2612.50540](https://arxiv.org/abs/2612.50540)

BB-GRPO is a small modification of GRPO that shortens the reasoning of thinking models. After group normalization, every correct response receives an additive bonus proportional to how much shorter its reasoning is than the longest correct reasoning in the same group. The bonus is non-negative and is not centered, so a correct response is never penalized for its length. Both the bonus and the policy loss are computed on reasoning tokens only.

```python
max_L = max(lengths * rewards)  # longest correct reasoning in the group
bonus = (1.0 - lengths / max_L) * rewards  # in [0, 1), zero for incorrect responses
advantage = grpo_advantage + BONUS_LAMBDA * bonus
```

The full rule is in `advantage.py`.

## Results

MATH-500 (n = 500), Qwen3.5-4B with LoRA, 8,192-token budget, one sample per question.

| Checkpoint | Accuracy (%) | Median reasoning tokens |
|---|---|---|
| Base model | 50.0 | 7,475 |
| BB-GRPO, λ = 0.75, run 1 | 93.2 | 508 |
| BB-GRPO, λ = 0.75, run 2 | 91.6 | 534 |

See the paper for the comparison with other length-aware advantage rules.

## Installation

Python 3.12 and a CUDA GPU are required. The experiments in the paper were run on a single GPU with 96 GB of memory.

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Usage

```bash
python bbgrpo.py
```

The script trains Qwen3.5-4B with LoRA for 200 episodes on level 4-5 questions from the MATH training split, evaluates on 96 level 4-5 questions from MATH-500 every 50 episodes, and saves the LoRA weights and the optimizer state to `bbgrpo_lora_{episode}.pth`.

Hyperparameters are set in `const.py`. The bonus weight is `BONUS_LAMBDA` (0.75 in the main experiments).

## Files

| File | Content |
|---|---|
| `bbgrpo.py` | training loop |
| `advantage.py` | BB-GRPO advantage |
| `loss.py` | policy loss on reasoning tokens |
| `evaluation.py` | validation |
| `lora.py` | LoRA layers |
| `utils.py` | data, tokenization, and reward helpers |
| `const.py` | hyperparameters |

## Citation

```bibtex
@misc{lavrenov2026bbgrpo,
      title={{BB-GRPO}: An Uncentered Brevity Bonus for Chain-of-Thought Compression},
      author={Anar Lavrenov},
      year={2026},
      eprint={2612.50540},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.50540}
}
```
