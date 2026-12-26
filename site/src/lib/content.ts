/*
 * Words on the site. Every measured number lives in results.ts, read from
 * the repository's results/*.json, so nothing here can go stale.
 */

export const site = {
  name: 'kvfold',
  version: '0.3.0',
  tagline: 'KV cache compression for decoder-only LLMs, with measured trade-offs.',
  repo: 'https://github.com/sachncs/kvcompress',
  author: 'sachin',
  license: 'Apache-2.0',
  paper: {
    title:
      'A JoLT for the KV Cache: Near-Lossless KV Cache Compression via Joint Tucker and JL-Residual Allocation for LLMs',
    authors: 'Krishnan, R. & Schulz, V.',
    year: '2026',
    arxiv: '2607.12550',
    url: 'https://arxiv.org/abs/2607.12550',
  },
} as const;

export const navLinks = [
  { label: 'Results', href: '?page=home#results' },
  { label: 'Methods', href: '?page=home#methods' },
  { label: 'Quickstart', href: '?page=home#quickstart' },
  { label: 'Status', href: '?page=home#status' },
  { label: 'Docs', href: '?page=docs' },
];

export const heroCode = `from kvfold import Compression

# any ratio > 1; exiting restores the model
with Compression.enable(model, "jolt", ratio=3.0) as s:
    out = model.generate(**inputs, max_new_tokens=64)

s.stats.snapshot()["ratio"]   # about 3.0`;

export type Method = {
  name: string;
  label: string;
  rate: string;
  summary: string;
  when: string;
  speedLabel?: string;
};

export const methods: Method[] = [
  {
    name: 'jolt',
    label: 'JoLT',
    rate: 'any ratio > 1',
    summary:
      'Partial Tucker factors plus a quantised residual; ranks and bit widths chosen per layer under an exact byte budget.',
    when: 'Ratios no quantiser offers (3x, 6x), or an exact memory budget.',
    speedLabel: 'jolt@4x',
  },
  {
    name: 'flash',
    label: 'Flash',
    rate: 'any ratio > 1',
    summary: 'JoLT with a seeded randomised token-mode SVD: faster to compress, near-identical error.',
    when: 'Same as JoLT, when compress time matters.',
    speedLabel: 'flash@4x',
  },
  {
    name: 'int8 · int4 · int2',
    label: 'Integer',
    rate: '2x · 4x · 8x',
    summary: 'Symmetric per-channel integer codes using all 2^b levels, with a clipping search at 2 and 4 bits.',
    when: 'Whenever one sits at your ratio: best perplexity at equal memory, with sinks stored exactly.',
    speedLabel: 'int4',
  },
  {
    name: 'fp8',
    label: 'Float8',
    rate: '2x',
    summary: 'Scaled E4M3 / E5M2 with per-channel scales. Not available on Apple MPS.',
    when: 'Hardware with native FP8.',
    speedLabel: 'fp8',
  },
  {
    name: 'low',
    label: 'Low-rank',
    rate: 'any ratio > 1',
    summary: 'Truncated SVD. Real KV caches are not low rank enough for it to compete.',
    when: 'As a reference point only.',
    speedLabel: 'low@4x',
  },
  {
    name: 'pass',
    label: 'Pass',
    rate: '1x',
    summary: 'Identity baseline for A/B tests and regression guards.',
    when: 'Checking a measurement pipeline.',
  },
];

export type Step = { title: string; body: string; code: string; language: string };

export const steps: Step[] = [
  {
    title: 'Install',
    body: 'Pre-release: install from source into a virtual environment.',
    code: `git clone https://github.com/sachncs/kvcompress
cd kvcompress
python -m pip install -e ".[bench]"`,
    language: 'bash',
  },
  {
    title: 'Enable on a model',
    body: 'One context manager wraps the model’s cache hook. No weights change; leaving the block restores the model.',
    code: `import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kvfold import Compression

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tok("Hello, my name is", return_tensors="pt")

with Compression.enable(model, "jolt", ratio=3.0) as session, torch.no_grad():
    out = model.generate(**ids, max_new_tokens=32, do_sample=False)
    print(session.stats.snapshot()["ratio"])`,
    language: 'python',
  },
  {
    title: 'Measure on your model',
    body: 'Capture K/V from your own model and compare methods at equal memory before choosing.',
    code: `kvfold capture --model gpt2 --layer 0 --layer 11 --output my_kv.safetensors
kvfold benchmark --suite reconstruction --kv my_kv.safetensors \\
    --method jolt --method int4 --method int2 --ratio 4 --ratio 8`,
    language: 'bash',
  },
];

export type Status = { name: string; state: 'verified' | 'pending'; body: string };

export const status: Status[] = [
  {
    name: 'Hugging Face Transformers',
    state: 'verified',
    body: 'Decoder-only causal LMs using DynamicCache. Generation is integration-tested on GPT-2, on CPU and Apple MPS.',
  },
  {
    name: 'Measured quality',
    state: 'verified',
    body: 'Reconstruction error and WikiText-2 perplexity on GPT-2 small and TinyLlama 1.1B, committed with provenance.',
  },
  {
    name: 'vLLM',
    state: 'pending',
    body: 'Export and import of compressed caches work without vLLM; the offload handler targets 0.19.x but has not run on real vLLM.',
  },
  {
    name: 'CUDA and Triton kernel',
    state: 'pending',
    body: 'Optional fused Tucker reconstruction; PyTorch is the reference path. Waiting on an NVIDIA runner.',
  },
  {
    name: 'Long contexts',
    state: 'pending',
    body: 'Measured at 256 to 512 tokens. JoLT recompresses the cache on update, so long generations are untested.',
  },
];

export const faqs = [
  {
    q: 'Does it change the model?',
    a: 'No weights are modified. kvfold wraps the model’s cache-preparation hook, so only that model’s generation cache stores compressed payloads. Leaving the with block restores it exactly.',
  },
  {
    q: 'Should I use JoLT or a quantiser?',
    a: 'If an integer quantiser sits at your ratio, use it: at equal memory int8 ties JoLT and int4 and int2 beat it on perplexity, even though JoLT has lower reconstruction error. Use JoLT for the ratios in between (3x, 6x) or when you need an exact byte budget.',
  },
  {
    q: 'What are attention sinks, and why store them exactly?',
    a: 'A few tokens per layer, such as the first token and some delimiters, take most of the attention while their value vectors are tiny. Any low-bit code gives them an error larger than the value itself, and attention amplifies it. kvfold finds them from the values alone and stores at most 2% of tokens exactly; it is on by default (sinks=0.2) and costs a few percent of memory. sinks=None reproduces the paper.',
  },
  {
    q: 'Why compare at equal memory rather than at 4x?',
    a: 'Quantisers carry per-channel scales, so int4 on float16 is 3.99x, not 4x, and JoLT at exactly 4x would have slightly less memory. Every comparison on this page gives JoLT the quantiser’s exact byte count.',
  },
  {
    q: 'Which models are supported?',
    a: 'Decoder-only causal LMs whose cache goes through DynamicCache. GPT-2 is integration-tested and TinyLlama is measured; broader model, long-context and CUDA coverage are still open.',
  },
  {
    q: 'Is this the official paper code?',
    a: 'No. kvfold is an independent re-implementation. The algorithm and theory belong to the paper’s authors; cite the paper, not this repository.',
  },
];

export const footerLinks = {
  product: [
    { label: 'Results', href: '?page=home#results' },
    { label: 'Methods', href: '?page=home#methods' },
    { label: 'Quickstart', href: '?page=home#quickstart' },
    { label: 'Status', href: '?page=home#status' },
  ],
  resources: [
    { label: 'Documentation', href: '?page=docs' },
    { label: 'Developer onboarding', href: '?page=onboarding' },
    { label: 'Examples', href: '?page=examples' },
    { label: 'Paper on arXiv', href: 'https://arxiv.org/abs/2607.12550' },
  ],
  community: [
    { label: 'GitHub', href: 'https://github.com/sachncs/kvcompress' },
    { label: 'Issues', href: 'https://github.com/sachncs/kvcompress/issues' },
    { label: 'Release notes', href: 'https://github.com/sachncs/kvcompress/releases' },
    { label: 'License (Apache-2.0)', href: 'https://github.com/sachncs/kvcompress/blob/master/LICENSE' },
  ],
} as const;
