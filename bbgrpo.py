import torch
from torch import nn
from datasets import load_dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from advantage import bbgrpo_advantage
from const import *
from utils import *
from evaluation import evaluate
from loss import grpo_loss
from lora import apply_lora

device = "cuda" if torch.cuda.is_available() else "cpu"

policy_model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT, dtype="bfloat16", device_map=device
)
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, use_fast=True)

THINK_START_ID = tokenizer.encode("<think>")[0]
THINK_END_ID = tokenizer.encode("</think>")[0]

policy_model.gradient_checkpointing_enable()
torch.manual_seed(SEED)


subjects = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
all_ = []
for sub in subjects:
    data = load_dataset("EleutherAI/hendrycks_math", sub, split="train")
    all_.append(data)
train_dataset = concatenate_datasets(all_)

train_dataset = train_dataset.filter(lambda x: x["level"] in ("Level 5", "Level 4"))
train_dataset = balance_level(train_dataset).shuffle(seed=SEED).select(range(TRAIN_NUM))

valid_dataset = load_dataset("HuggingFaceH4/MATH-500")["test"]
valid_dataset = valid_dataset.filter(lambda x: x["level"] in (5, 4))
valid_dataset = valid_dataset.shuffle(seed=SEED).select(range(VAL_NUM))

apply_lora(policy_model, rank=RANK, alpha=ALPHA)

for name, param in policy_model.named_parameters():
    if "lora" not in name:
        param.requires_grad = False
    else:
        param.data = param.data.to(torch.float32)

tot_param = sum(param.numel() for param in policy_model.parameters())
tr_param = sum(
    param.numel() for param in policy_model.parameters() if param.requires_grad
)

print(f"Trainable percentage: {tr_param / tot_param:.3f}")

optimizer = torch.optim.AdamW(
    [p for p in policy_model.parameters() if p.requires_grad], lr=LR, fused=True
)

policy_model.eval()
optimizer.zero_grad()

for step, sample in enumerate(tqdm(train_dataset)):
    question = sample["problem"]
    answer = sample["solution"]

    inputs = tokenize(question, tokenizer).to(policy_model.device)
    prompt_len = inputs["input_ids"].shape[1]

    group_thinking_ids = []
    group_thinking_lengths = []
    group_logprobs = []
    group_rewards = []
    group_PL = []

    with torch.no_grad():
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            outputs = policy_model.generate(
                **inputs,
                do_sample=True,
                temperature=TEMPERATURE,
                max_new_tokens=MAX_GENERATION_TOKENS,
                top_k=0,
                top_p=1.0,
                num_return_sequences=G,
            )

        for g in range(G):
            output = outputs[g]

            if THINK_END_ID not in output:
                thinking_ids = output[prompt_len:]
                thinking_ids = thinking_ids[thinking_ids != tokenizer.pad_token_id]

                reward = 0
            else:
                eot = (output == THINK_END_ID).nonzero()[0].item() + 1
                thinking_ids = output[prompt_len:eot]
                reward = if_reward(answer, tokenizer.decode(output[eot:]))

            group_thinking_ids.append(thinking_ids)
            group_thinking_lengths.append(thinking_ids.shape[0])
            group_rewards.append(reward)

            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logprobs = pick_logprobs(
                    thinking_ids, inputs["input_ids"], prompt_len, policy_model
                )
            group_logprobs.append(logprobs)

            group_PL.append(torch.cat([inputs["input_ids"].squeeze(0), thinking_ids]))

    advantages = bbgrpo_advantage(group_rewards, group_thinking_lengths)

    acc = torch.mean(torch.tensor(group_rewards, dtype=torch.float32)).item()
    mean_len = torch.mean(
        torch.tensor(group_thinking_lengths, dtype=torch.float32)
    ).item()
    print(f" Acc: {acc:.3f} | Mean Length: {mean_len:.3f} | Level: {sample['level']}")

    if (step + 1) % EVAL_EVERY == 0:
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            metrics = evaluate(
                policy_model, valid_dataset, EVAL_BATCH_SIZE, tokenizer, THINK_END_ID
            )
            (
                val_acc,
                val_mean_len,
                val_median_len,
                val_q_75_len,
                val_q_95_len,
                resp_median,
                per_level,
            ) = metrics
        print(
            f" Episode: {step + 1} | "
            f"Val Acc: {val_acc:.2f} | "
            f"Val Mean Length: {val_mean_len} | "
            f"Val Median Length: {val_median_len} | "
            f"Val Q75 Length : {val_q_75_len} | "
            f"Val Q95 Length : {val_q_95_len} | "
            f"Val Median Response Length : {resp_median} | "
        )

        for lv, (acc, med_th, med_resp, n) in per_level.items():
            print(
                f"Level {lv}: Accuracy: {acc:.3f} | Median Thinking Length: {med_th:.3f} | Median Response Length: {med_resp:.3f} | N: {n}"
            )

        torch.save(
            {
                "model": {
                    n: p.detach().cpu()
                    for n, p in policy_model.named_parameters()
                    if p.requires_grad
                },
                "optimizer": optimizer.state_dict(),
            },
            f"bbgrpo_lora_{step + 1}.pth",
        )

    if advantages.abs().sum() == 0:
        continue

    logprobs_padded = pad_logrpobs(group_logprobs)
    tokens_padded, attention_mask = pad_sequences(group_PL, tokenizer)

    policy_model.train()

    perm = torch.argsort(torch.tensor(group_thinking_lengths))

    for start in range(0, tokens_padded.shape[0], MINIBATCH_SIZE):
        end = start + MINIBATCH_SIZE
        mb_inds = perm[start:end]

        lens = [group_thinking_lengths[i] for i in mb_inds.tolist()]
        m = max(lens)

        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            loss = grpo_loss(
                policy_model,
                tokens_padded[mb_inds, : prompt_len + m],
                attention_mask[mb_inds, : prompt_len + m],
                logprobs_padded[mb_inds, :m],
                advantages[mb_inds],
                lens,
                prompt_len,
                device,
            )

            loss = loss * len(mb_inds) / G

        loss.backward()

    nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad()

    policy_model.eval()
