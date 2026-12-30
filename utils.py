from collections import Counter

import torch
from datasets import concatenate_datasets
from math_verify import parse, verify
from torch import nn

from const import SEED


def balance_level(ds, seed=SEED):
    unique_values = ds.unique("level")
    co = Counter(ds["level"])
    min_count = min(v for v in co.values())

    balanced = []

    for vc in unique_values:
        subset = ds.filter(lambda x, vc=vc: x["level"] == vc)
        subset = subset.shuffle(seed=seed).select(range(min_count))
        balanced.append(subset)

    conc_ = concatenate_datasets(balanced).shuffle(seed=seed)

    return conc_


def if_reward(gold: str, pred: str) -> float:
    gold_parsed = parse(gold)
    pred_parsed = parse(pred)

    return 1.0 if verify(gold_parsed, pred_parsed) else 0.0


def tokenize(user_message: str, tokenizer) -> dict[str, torch.Tensor]:

    messages = [
        {
            "role": "system",
            "content": r"Please reason step by step, and put your final answer within \boxed{}.",
        },
        {"role": "user", "content": user_message},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=True,
        return_tensors="pt",
    )

    return inputs


def batch_tokenize(prompts: list[str], tokenizer) -> torch.Tensor:

    tokenizer.padding_side = "left"

    messages = [
        [
            {
                "role": "system",
                "content": r"Please reason step by step, and put your final answer within \boxed{}.",
            },
            {"role": "user", "content": p},
        ]
        for p in prompts
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )

    tokenizer.padding_side = "right"

    return inputs


def pick_logprobs(
    thinking_ids: torch.Tensor,
    prompt: torch.Tensor,
    prompt_len: int,
    policy_model: nn.Module,
) -> torch.Tensor:

    if prompt.ndim > 1:
        prompt = prompt.squeeze(0)

    sample = torch.cat((prompt, thinking_ids))
    logits = policy_model(sample.unsqueeze(0)).logits.squeeze(0)
    logits = logits[prompt_len - 1 : -1].float()
    logprobs = torch.log_softmax(logits, dim=1)
    selected_logprobs = torch.gather(
        logprobs, dim=1, index=thinking_ids.unsqueeze(1)
    ).squeeze(1)

    return selected_logprobs


def pad_logrpobs(group_logprobs):

    L = [t.size(0) for t in group_logprobs]
    max_L = max(L)
    B = len(L)

    logprobs_padded = torch.zeros(B, max_L)

    for i, t in enumerate(group_logprobs):
        logprobs_padded[i, : t.size(0)] = t

    return logprobs_padded


def pad_sequences(group_PL, tokenizer):

    B = len(group_PL)
    max_L = max([t.size(0) for t in group_PL])

    tokens_padded = torch.full(size=(B, max_L), fill_value=tokenizer.pad_token_id)
    attention_mask = torch.zeros(B, max_L)

    for i, t in enumerate(group_PL):
        tokens_padded[i, : t.size(0)] = t
        attention_mask[i, : t.size(0)] = 1

    return tokens_padded, attention_mask
