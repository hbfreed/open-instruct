# SFT Packing for Distillation

Notes on implementing efficient batching with packing for knowledge distillation.

## Overview

Two approaches for handling variable-length sequences:
1. **Standard padding** - pad all sequences to max length in batch (simple, wasteful)
2. **Packing** - concatenate sequences, use `position_ids` to signal boundaries to flash attention

## How Packing Works with Flash Attention

Flash attention detects sequence boundaries from `position_ids`. When position IDs **don't monotonically increase** (i.e., reset at each sequence), the flash attention utilities automatically compute `cu_seq_lens` internally via `prepare_fa2_from_position_ids`.

```
position_ids: [0,1,2,3, 0,1,2, 0,1,2,3,4]  # 3 sequences
                ^^^^    ^^^    ^^^^^^^^^
```

No need to pass `cu_seq_lens_q/k` directly - just `position_ids`.

**References:**
- [HuggingFace Transformers PR #31629](https://github.com/huggingface/transformers/pull/31629)
- [open_instruct/padding_free_collator.py](/home/user/open-instruct/open_instruct/padding_free_collator.py)

---

## Full Implementation

### 1. Tensorize Dataset

```python
def tensorize_with_length(dataset):
    """Tensorize dataset, storing lengths for efficient packing."""
    tensorized = []
    max_len = 0
    for example in dataset:
        ids = example['input_ids_prompt'] + example['input_ids_completion']
        length = len(ids)
        max_len = max(max_len, length)
        tensorized.append({
            'input_ids': torch.tensor(ids),
            'position_ids': torch.arange(length),
            'teacher_indices': torch.tensor(example['teacher_indices']),
            'teacher_logprobs': torch.tensor(example['teacher_logprobs']),
            'length': length,
        })
    return tensorized, max_len
```

### 2. Check Length Distribution

```python
import numpy as np

lengths = [ex['length'] for ex in train_examples]
print(f"Length stats:")
print(f"  Min: {min(lengths)}, Max: {max(lengths)}")
print(f"  Mean: {np.mean(lengths):.0f}, Median: {np.median(lengths):.0f}")
print(f"  Std: {np.std(lengths):.0f}")

# Histogram
buckets = [0, 256, 512, 1024, 2048, 4096, float('inf')]
for i in range(len(buckets)-1):
    count = sum(1 for l in lengths if buckets[i] <= l < buckets[i+1])
    print(f"  {buckets[i]}-{buckets[i+1]}: {count} ({count/len(lengths)*100:.1f}%)")
```

### 3. Choose Pack Length

Flash attention block sizes are typically 64 or 128. Any multiple of 128 works well:
- 2048, 2176, 2560, 3072, 3584, 4096, etc.

```python
def round_to_multiple(x, multiple=128):
    return ((x + multiple - 1) // multiple) * multiple

pack_length = round_to_multiple(max_len, 128)
```

### 4. Pack with Pairing

```python
import torch.nn.functional as F

def pack_to_length_with_pairing(examples, pack_length, pad_token_id=0, pin_memory=True):
    """
    Pack examples into batches of exactly pack_length using pairing.
    Sorts by length, pairs long with short, pads remainder.
    """
    sorted_examples = sorted(examples, key=lambda x: x['length'], reverse=True)

    packed_batches = []
    used = [False] * len(sorted_examples)

    total_real_tokens = 0
    total_padded_tokens = 0

    for i, ex in enumerate(sorted_examples):
        if used[i]:
            continue

        current_batch = [ex]
        current_len = ex['length']
        used[i] = True

        # Greedily find more examples that fit (search from smallest up)
        for j in range(len(sorted_examples) - 1, i, -1):
            if used[j]:
                continue
            if current_len + sorted_examples[j]['length'] <= pack_length:
                current_batch.append(sorted_examples[j])
                current_len += sorted_examples[j]['length']
                used[j] = True

        packed_batches.append((current_batch, current_len))
        total_real_tokens += current_len
        total_padded_tokens += pack_length - current_len

    # Print diagnostics
    efficiency = total_real_tokens / (total_real_tokens + total_padded_tokens) * 100
    print(f"Packing stats:")
    print(f"  Total batches: {len(packed_batches)}")
    print(f"  Real tokens: {total_real_tokens:,}")
    print(f"  Padding tokens: {total_padded_tokens:,}")
    print(f"  Efficiency: {efficiency:.1f}%")
    print(f"  Avg sequences per batch: {len(examples) / len(packed_batches):.1f}")

    # Collate and pad each batch to pack_length
    collated = []
    for batch_examples, total_len in packed_batches:
        pad_len = pack_length - total_len

        input_ids = torch.cat([ex['input_ids'] for ex in batch_examples])
        position_ids = torch.cat([ex['position_ids'] for ex in batch_examples])
        teacher_indices = torch.cat([ex['teacher_indices'] for ex in batch_examples])
        teacher_logprobs = torch.cat([ex['teacher_logprobs'] for ex in batch_examples])

        # Pad to pack_length
        if pad_len > 0:
            input_ids = F.pad(input_ids, (0, pad_len), value=pad_token_id)
            position_ids = F.pad(position_ids, (0, pad_len), value=0)
            # For teacher stuff, pad with zeros (masked in loss anyway)
            teacher_indices = F.pad(teacher_indices, (0, 0, 0, pad_len), value=0)
            teacher_logprobs = F.pad(teacher_logprobs, (0, 0, 0, pad_len), value=0.0)

        batch = {
            'input_ids': input_ids[None],
            'position_ids': position_ids[None],
            'teacher_indices': teacher_indices[None],
            'teacher_logprobs': teacher_logprobs[None],
            'pad_mask': torch.cat([
                torch.ones(total_len, dtype=torch.bool),
                torch.zeros(pad_len, dtype=torch.bool)
            ])[None],  # True = real token, False = pad
        }
        if pin_memory:
            batch = {k: v.pin_memory() for k, v in batch.items()}
        collated.append(batch)

    return collated
```

### 5. Caching

```python
import os

def get_cache_path(dataset_name, pack_length, split):
    return f"cache/packed_{dataset_name}_{split}_{pack_length}.pt"

def pack_dataset_cached(examples, pack_length, pad_token_id, cache_path, pin_memory=True):
    if os.path.exists(cache_path):
        print(f"Loading cached batches from {cache_path}")
        batches = torch.load(cache_path)
        if pin_memory:
            batches = [{k: v.pin_memory() for k, v in b.items()} for b in batches]
        return batches

    print(f"Packing batches (will cache to {cache_path})...")
    batches = pack_to_length_with_pairing(examples, pack_length, pad_token_id, pin_memory=False)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(batches, cache_path)

    if pin_memory:
        batches = [{k: v.pin_memory() for k, v in b.items()} for b in batches]
    return batches
```

---

## Full Training Script

```python
'''Distilling training loop, using KL Divergence with packing.'''
import torch
import torch.nn.functional as F
from liger_kernel.transformers import AutoLigerKernelForCausalLM, LigerKLDIVLoss
from datasets import load_dataset
from tqdm import tqdm
import wandb
import time
import random
import os
import numpy as np

TEACHER = "allenai/Olmo-3-7B-Instruct"
STUDENT = "pruned_models/pruned_olmo3_4096_16_29"
device = 'cuda'
online = False

# Load and split
train_test = load_dataset("hbfreed/Dolci-Instruct-RL-Completions", split='train').train_test_split(test_size=0.02, seed=1223)
train_data = train_test['train']
val_data = train_test['test']

# Tensorize
def tensorize_with_length(dataset):
    tensorized = []
    max_len = 0
    for example in tqdm(dataset, desc="Tensorizing"):
        ids = example['input_ids_prompt'] + example['input_ids_completion']
        length = len(ids)
        max_len = max(max_len, length)
        tensorized.append({
            'input_ids': torch.tensor(ids),
            'position_ids': torch.arange(length),
            'teacher_indices': torch.tensor(example['teacher_indices']),
            'teacher_logprobs': torch.tensor(example['teacher_logprobs']),
            'length': length,
        })
    return tensorized, max_len

print("Tensorizing datasets...")
train_examples, train_max_len = tensorize_with_length(train_data)
val_examples, val_max_len = tensorize_with_length(val_data)

# Check distribution
lengths = [ex['length'] for ex in train_examples]
print(f"Length stats: min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.0f}, median={np.median(lengths):.0f}")

# Round to multiple of 128
def round_to_multiple(x, multiple=128):
    return ((x + multiple - 1) // multiple) * multiple

pack_length = round_to_multiple(train_max_len, 128)
print(f"Pack length: {pack_length}")

# Load tokenizer for pad_token_id
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(STUDENT)
pad_token_id = tokenizer.pad_token_id or 0

# Pack with caching
train_batches = pack_dataset_cached(
    train_examples,
    pack_length,
    pad_token_id,
    cache_path=f"cache/packed_dolci_train_{pack_length}.pt"
)
val_batches = pack_dataset_cached(
    val_examples,
    pack_length,
    pad_token_id,
    cache_path=f"cache/packed_dolci_val_{pack_length}.pt",
    pin_memory=False
)

num_steps = len(train_batches)
eval_every = max(1, int(num_steps * 0.1))
accumulation_steps = 1

print(f"Distilling {STUDENT} with {TEACHER} as teacher...")
student = AutoLigerKernelForCausalLM.from_pretrained(
    STUDENT,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2"
)
student = student.to(device)
student = torch.compile(student, fullgraph=True)

optimizer = torch.optim.AdamW(student.parameters(), lr=2e-4, fused=True)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=4.5e-7)
kld_loss = LigerKLDIVLoss(log_target=True)

wandb.init(
    project="olmo-distillation",
    config={
        "teacher": TEACHER,
        "student": STUDENT,
        "pack_length": pack_length,
        "num_batches": num_steps,
        "accumulation_steps": accumulation_steps,
        "lr_start": 2e-4,
        "lr_end": 4.5e-7,
        "dataset_size": len(train_examples),
        "online": online,
    }
)

def eval():
    student.eval()
    val_loss = 0
    for batch in val_batches:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.inference_mode():
            student_logprobs = F.log_softmax(
                student(batch['input_ids'], position_ids=batch['position_ids']).logits,
                dim=-1
            )
            # Mask out padding
            pad_mask = batch['pad_mask']
            student_logprobs_at_topk = student_logprobs.gather(-1, batch['teacher_indices'])
            student_logprobs_at_topk = student_logprobs_at_topk[pad_mask]
            teacher_logprobs = batch['teacher_logprobs'][pad_mask]
            val_loss += kld_loss(student_logprobs_at_topk, teacher_logprobs).item()
    student.train()
    return val_loss / len(val_batches)

# Training loop
random.shuffle(train_batches)
pbar = tqdm(train_batches)
for step, batch in enumerate(pbar):
    step_start_time = time.time()
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    student_logprobs = F.log_softmax(
        student(batch['input_ids'], position_ids=batch['position_ids']).logits,
        dim=-1
    )

    # Mask out padding
    pad_mask = batch['pad_mask']
    student_logprobs_at_topk = student_logprobs.gather(-1, batch['teacher_indices'])
    student_logprobs_at_topk = student_logprobs_at_topk[pad_mask]
    teacher_logprobs = batch['teacher_logprobs'][pad_mask]

    loss = kld_loss(student_logprobs_at_topk, teacher_logprobs) / accumulation_steps
    loss.backward()

    if (step + 1) % accumulation_steps == 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=float('inf'))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        step_time = time.time() - step_start_time
        num_tokens = pad_mask.sum().item()
        throughput = num_tokens / step_time

        wandb.log({
            "train/loss": loss.item() * accumulation_steps,
            "train/lr": scheduler.get_last_lr()[0],
            "train/grad_norm": grad_norm.item(),
            "train/throughput": throughput,
            "train/step": step,
        })
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    if (step + 1) % eval_every == 0:
        val_loss = eval()
        wandb.log({"eval/loss": val_loss, "train/step": step})
        pbar.set_postfix(val_loss=f"{val_loss:.4f}")
        path = f"checkpoints/{STUDENT.split('/')[1]}_step_{step}"
        student.save_pretrained(path)
        torch.save({
            'step': step,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'val_loss': val_loss,
        }, path + "/training_state.pt")

wandb.finish()
```

---

## Notes on Long Context

Packing shorter sequences doesn't teach long-range attention within a single coherent document. The model sees `position_ids` reset and knows they're separate sequences. If long context performance matters, include actual long documents in training data rather than just packing short ones.

## Efficiency Considerations

- **If efficiency < 80%**: Consider variable batch lengths (don't pad to fixed length), or multiple pack targets (1024, 2048, 4096 buckets)
- **Padding waste is memory, not compute** - padded tokens are masked out in loss
- **Pin memory + non_blocking transfers** - faster CPU→GPU with `v.to(device, non_blocking=True)`
