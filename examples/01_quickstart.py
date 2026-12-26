"""01 — Quickstart.

Loads GPT-2, enables 3x KV-cache compression for the duration of a ``with``
block, generates a short continuation and prints the cache statistics.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvfold.api import Compression

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    inputs = tokenizer("The capital of France is", return_tensors="pt")

    with Compression.enable(model, "flash", ratio=3.0) as session, torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=15, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        print(tokenizer.decode(output[0]))
        print("stats:", session.stats.snapshot())
