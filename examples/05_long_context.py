"""05 — Long-context smoke test.

Buries a "needle" in a ~400-token GPT-2 prompt and compares the uncompressed
answer with a 3x-compressed one.
"""

import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvfold.api import Compression

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

    words = ("The grass is green. The sky is blue. The sun is yellow. " * 25).split()
    position = random.Random(0).randint(0, len(words))
    words[position:position] = ["The", "secret", "code", "is", "12345."]
    prompt = " ".join(words) + "\n\nQuestion: What is the secret code?\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    print(f"prompt tokens: {inputs.input_ids.shape[1]}")

    for target in (1.0, 0.33):
        with Compression.enable(model, "flash", target_memory=target), torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        answer = tokenizer.decode(output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        print(f"[target_memory={target}] {answer!r}")
