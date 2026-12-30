import torch
from torch import nn

from const import EVAL_SEED, MAX_GENERATION_TOKENS
from utils import batch_tokenize, if_reward


@torch.no_grad()
def evaluate(
    model: nn.Module, valid_dataset, batch_size: int, tokenizer, THINK_END_ID: int
):
    torch.manual_seed(EVAL_SEED)
    model.eval()

    lengths = []
    rewards = []
    response_lengths = []
    all_levels = []

    for i in range(0, len(valid_dataset), batch_size):
        batch = valid_dataset.skip(i).take(batch_size)
        questions = [q for q in batch["problem"]]
        answers = [a for a in batch["answer"]]
        levels = [l for l in batch["level"]]

        inputs = batch_tokenize(questions, tokenizer).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            repetition_penalty=1.0,
            max_new_tokens=MAX_GENERATION_TOKENS,
        )

        for n, output in enumerate(outputs):
            answer = answers[n]
            level = levels[n]

            if THINK_END_ID not in output:
                thinking_ids = output[prompt_len:]
                thinking_ids = thinking_ids[thinking_ids != tokenizer.pad_token_id]
                response_len = float("nan")
                reward = 0
            else:
                eot = (output == THINK_END_ID).nonzero()[0].item() + 1
                thinking_ids = output[prompt_len:eot]
                response_ids = output[eot:]
                response_ids = response_ids[response_ids != tokenizer.pad_token_id]
                response_len = response_ids.shape[0]
                reward = if_reward(
                    "$" + answer + "$",
                    tokenizer.decode(output[eot:], skip_special_tokens=True),
                )

            rewards.append(reward)
            lengths.append(thinking_ids.shape[0])
            all_levels.append(int(level))
            response_lengths.append(response_len)

    rewards = torch.tensor(rewards, dtype=torch.float32)
    lengths = torch.tensor(lengths, dtype=torch.float32)
    response_lengths = torch.tensor(response_lengths, dtype=torch.float32)
    all_levels = torch.tensor(all_levels)

    per_level = {}
    for lv in range(1, 6):
        m = all_levels == lv
        if m.any():
            per_level[lv] = (
                rewards[m].mean().item(),
                lengths[m].median().item(),
                response_lengths[m].nanmedian().item(),
                int(m.sum()),
            )

    return (
        torch.mean(rewards).item(),
        torch.mean(lengths).item(),
        torch.median(lengths).item(),
        torch.quantile(lengths, q=0.75).item(),
        torch.quantile(lengths, q=0.95).item(),
        response_lengths.nanmedian().item(),
        per_level,
    )
