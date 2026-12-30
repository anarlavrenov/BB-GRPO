import torch

from const import BONUS_LAMBDA


def bbgrpo_advantage(rewards: list[float], lengths: list[int]) -> torch.Tensor:

    if not isinstance(rewards, torch.Tensor):
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if not isinstance(lengths, torch.Tensor):
        lengths = torch.as_tensor(lengths, dtype=torch.float32)

    max_L = max(lengths * rewards)
    bonus = (1.0 - lengths / max_L) * rewards

    if torch.std(rewards) > 0:
        base_advantages = (rewards - torch.mean(rewards)) / torch.std(rewards)
        bb_advantages = base_advantages + BONUS_LAMBDA * bonus
        return bb_advantages
    else:
        if torch.sum(rewards) > 0:
            return BONUS_LAMBDA * bonus
        else:
            return torch.zeros_like(rewards)
