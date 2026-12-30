import torch
from torch import nn

from const import CLIP_EPS


def grpo_loss(
    policy_model: nn.Module,
    tokens_padded: torch.Tensor,
    attention_mask: torch.Tensor,
    logprobs_padded: torch.Tensor,
    advantages: torch.Tensor,
    group_thinking_lengths: list,
    prompt_len: int,
    device: str,
) -> torch.Tensor:

    tokens_padded = tokens_padded.to(device)
    attention_mask = attention_mask.to(device)
    logprobs_padded = logprobs_padded.to(device)

    new_logits = policy_model(tokens_padded, attention_mask=attention_mask).logits
    new_logits = new_logits[:, prompt_len - 1 : -1].float()
    new_logprobs = torch.log_softmax(new_logits, dim=-1).to(device)

    thinking_ids = tokens_padded[:, prompt_len:].to(device)

    new_logprobs = torch.gather(
        new_logprobs, index=thinking_ids.unsqueeze(-1), dim=-1
    ).squeeze(-1)

    logratio = new_logprobs - logprobs_padded
    ratio = torch.exp(logratio)

    advantages = advantages.unsqueeze(1).to(device)
    obj_unclipped = ratio * advantages
    obj_clipped = ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS) * advantages

    m = max(group_thinking_lengths)
    mask = (
        (
            torch.arange(m).expand(len(group_thinking_lengths), m)
            < torch.tensor(group_thinking_lengths).unsqueeze(1)
        )
        .to(torch.float32)
        .to(device)
    )

    loss = torch.min(obj_unclipped, obj_clipped) * mask
    per_response_loss = loss.sum(dim=1) / mask.sum(dim=1)
    loss = -per_response_loss.mean()

    return loss
