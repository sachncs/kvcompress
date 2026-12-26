export const site = {
  name: 'kvfold',
  tagline: 'Universal plug-and-play KV cache compression.',
  description:
    'kvfold compresses the KV cache of decoder-only LLMs: JoLT, Flash, integer, FP8 and low-rank baselines behind one Compressor interface, with measured, reproducible trade-offs.',
  repo: 'sachncs/kvcompress',
  author: 'sachin',
  license: 'Apache-2.0',
  paper: {
    title: 'A JoLT for the KV Cache: Near-Lossless KV Cache Compression via Joint Tucker and JL-Residual Allocation for LLMs',
    authors: 'Krishnan, R. & Schulz, V.',
    year: '2026',
    arxiv: '2607.12550',
    url: 'https://arxiv.org/abs/2607.12550',
  },
} as const;

export const navLinks = [
  { label: 'Methods', href: '?page=home#methods' },
  { label: 'How it works', href: '?page=home#how' },
  { label: 'Benchmarks', href: '?page=home#benchmarks' },
  { label: 'Integrations', href: '?page=home#integrations' },
  { label: 'Docs', href: '?page=docs' },
];

export const hero = {
  eyebrow: 'v0.3.0 · Open Source · Apache-2.0',
  title: 'KV cache, folded',
  subtitle:
    'A single function call reduces decoder-only LLM KV-cache memory — with explicit quality and compatibility trade-offs, inside Hugging Face.',
  primaryCta: { label: 'Install from source', href: '#install' },
  secondaryCta: { label: 'Read the paper', href: 'https://arxiv.org/abs/2607.12550' },
  codeLines: [
    { text: 'from', tone: 'kw' },
    { text: ' kvfold ' },
    { text: 'import', tone: 'kw' },
    { text: ' Compression\n' },
    { text: '\n' },
    { text: 'with', tone: 'kw' },
    { text: ' Compression.enable(\n    model,\n    ' },
    { text: '"flash"', tone: 'str' },
    { text: ',\n    target_memory=', tone: 'kw' },
    { text: '0.25', tone: 'num' },
    { text: ',\n' },
    { text: '):\n    model.generate(', tone: 'kw' },
    { text: '...', tone: 'str' },
    { text: ')', tone: 'kw' },
  ] as { text: string; tone?: 'kw' | 'str' | 'comment' | 'fn' | 'num' }[],
};

export const valueProps = [
  {
    title: 'One call. Every model.',
    description:
      'Compression.enable wraps a Hugging Face causal LM through a model-scoped cache hook. No model surgery; leave the with block to restore it.',
  },
  {
    title: 'Built around the JoLT paper.',
    description:
      'Independent implementation of Krishnan & Schulz (2026): partial Tucker factors, an exactly invertible rotated residual and a per-layer rate-distortion allocator.',
  },
  {
    title: 'Deployment paths, clearly scoped.',
    description:
      'vLLM export/import and an optional Triton kernel are exposed; GPU and vLLM hardware runs are still pending.',
  },
  {
    title: 'Honest failure modes.',
    description:
      'Published numbers include the cases where a plain quantiser wins. Old, wrong numbers are withdrawn, not hidden.',
  },
];

export const methods = [
  {
    name: 'jolt',
    label: 'JoLT',
    description:
      'Partial Tucker factors plus a rotated, quantised residual; ranks and bit widths chosen per layer under an exact byte budget.',
    ratio: 'any ratio > 1',
    quality: 'never worse than rotated quantisation at equal bytes',
  },
  {
    name: 'flash',
    label: 'Flash',
    description:
      'JoLT with a seeded randomised token-mode SVD, aimed at long contexts. Not yet benchmarked beyond 256 tokens.',
    ratio: 'any ratio > 1',
    quality: 'within 0.001 of JoLT on GPT-2',
    recommended: true,
  },
  {
    name: 'low',
    label: 'Low',
    description:
      'Truncated-SVD baseline. Real KV caches are not low rank enough for it to compete; kept as a reference point.',
    ratio: 'any ratio > 1',
    quality: 'poor on real K/V',
  },
  {
    name: 'int4',
    label: 'Int2 / Int4 / Int8',
    description:
      'Symmetric per-channel integer codes using all 2^b levels, with a clipping search at 2 and 4 bits. Fast and hard to beat at its own rate.',
    ratio: '7.96× / 3.99× / 2.00×',
    quality: 'fixed rate',
  },
  {
    name: 'fp8',
    label: 'Float8',
    description:
      'Scaled E4M3 / E5M2 stored as bit-cast bytes with per-channel scales. Not available on Apple MPS.',
    ratio: '2×',
    quality: 'fixed rate',
  },
  {
    name: 'pass',
    label: 'Pass',
    description:
      'Passthrough baseline. Useful for A/B tests, regression guards, and confirming a measurement pipeline.',
    ratio: '1×',
    quality: 'baseline',
  },
];

export const howSteps = [
  {
    n: '01',
    title: 'Wrap the cache.',
    body:
      'Compression.enable installs a model-scoped cache hook. The cache keeps only compressed payloads; attention sees reconstructed tensors.',
  },
  {
    n: '02',
    title: 'Pick a strategy.',
    body:
      'Choose jolt, flash, int2/int4/int8, fp8 or low. Or add your own: subclass Compressor, name it, and it registers itself.',
  },
  {
    n: '03',
    title: 'Set a budget.',
    body:
      'Pass a ratio (3.0) or a memory target (0.25). The allocator picks ranks and residual bits per layer, keys and values jointly, under an exact byte budget.',
  },
  {
    n: '04',
    title: 'Generate.',
    body:
      'Read compression stats from the session. Leave the with block, or call disable(), to restore the model exactly.',
  },
];

export type MemoryRow = { name: string; achieved: string; size: string };
export type SpeedRow = { name: string; compress: string; decompress: string };
export type FidelityRow = { name: string; kerr: string; verr: string; ratio: string };

export const memoryBenchmark = {
  title: 'Memory',
  method: 'JoLT · Flash · Low',
  rows: [
    { name: 'Pass', achieved: '1.00×', size: '786 KB' },
    { name: 'Int4', achieved: '3.99×', size: '197 KB' },
    { name: 'JoLT 4×', achieved: '4.02×', size: '196 KB' },
    { name: 'JoLT 8×', achieved: '8.08×', size: '97 KB' },
  ] satisfies MemoryRow[],
  note: 'GPT-2 small layer 0, K+V, 12 × 256 × 64, float16 (results/memory.json).',
};

export const speedBenchmark = {
  title: 'Speed',
  method: 'compress / decompress',
  rows: [
    { name: 'JoLT 4×', compress: '218.6 ms', decompress: '1.97 ms' },
    { name: 'Flash 4×', compress: '182.1 ms', decompress: '2.09 ms' },
    { name: 'Int4', compress: '17.5 ms', decompress: '1.21 ms' },
    { name: 'Low 4×', compress: '7.0 ms', decompress: '0.38 ms' },
  ] satisfies SpeedRow[],
  note: 'GPT-2 layer 0, K+V, macOS Apple Silicon CPU, 6 threads, mean of 5 calls (results/speed.json).',
};

export const fidelityBenchmark = {
  title: 'Fidelity',
  method: 'K / V relative error',
  rows: [
    { name: 'JoLT L0', kerr: '0.058', verr: '0.236', ratio: '4.02×' },
    { name: 'Int4 L0', kerr: '0.126', verr: '0.156', ratio: '3.99×' },
    { name: 'JoLT L11', kerr: '0.153', verr: '0.140', ratio: '4.03×' },
    { name: 'Int4 L11', kerr: '0.114', verr: '0.147', ratio: '3.99×' },
    { name: 'Low L0', kerr: '0.455', verr: '0.627', ratio: '4.18×' },
  ] satisfies FidelityRow[],
  note: 'GPT-2 layers 0 and 11 near 4× (results/reconstruction.json). On layer 11, int4 has the lower combined error (0.131 vs 0.147).',
};

export const benchmarkEvidence = {
  docsUrl: '?page=docs#benchmarks',
  memoryCommand: 'kvfold benchmark --suite memory --kv tests/fixtures/kv/gpt2.safetensors --ratio 2 --ratio 4 --ratio 8',
  speedCommand: 'kvfold benchmark --suite speed --kv tests/fixtures/kv/gpt2.safetensors --ratio 2 --ratio 4 --ratio 8',
  fidelityCommand: 'kvfold benchmark --suite reconstruction --kv tests/fixtures/kv/gpt2.safetensors --ratio 2 --ratio 4 --ratio 8',
} as const;

export const integrations = [
  {
    name: 'Hugging Face',
    description:
      'Model-scoped cache hook for decoder-only causal LMs that use DynamicCache. Integration-tested on GPT-2.',
    badge: 'validated CPU / MPS',
  },
  {
    name: 'vLLM',
    description:
      'VllmBridge exports and imports compressed caches (safetensors plus a versioned sidecar, written atomically). Offload targets vLLM 0.19.x offloading.',
    badge: 'API guarded · hardware pending',
  },
  {
    name: 'Triton',
    description:
      'Optional fused Tucker reconstruction kernel. PyTorch einsum is the reference path everywhere else.',
    badge: 'CUDA pending',
  },
];

export const codeSnippets = {
  install: `# Install from source while the package is pre-release
git clone https://github.com/sachncs/kvcompress
cd kvcompress
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,bench]"

# Optional hardware / serving extras
python -m pip install -e ".[triton]"   # CUDA/Triton path — pending hardware validation
python -m pip install -e ".[vllm]"     # vLLM API path — execution validation pending`,
  quickstart: `import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kvfold import Compression

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tok("Hello, my name is", return_tensors="pt")

# The cache is compressed transparently during generate().
with Compression.enable(model, "flash", target_memory=0.25) as session, torch.no_grad():
    out = model.generate(**ids, max_new_tokens=32, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    print(session.stats.snapshot()["ratio"])

print(tok.decode(out[0]))   # leaving the block restored the model`,
  methods: `from kvfold import Compressor

Compressor.create("jolt", ratio=3.0)
Compressor.create("flash", ratio=2.5)
Compressor.create("low", ratio=4.0)        # or rank=16
Compressor.create("int4", per_channel=True)
Compressor.create("fp8", variant="e5m2")
Compressor.create("pass")`,
} as const;

export const faqs = [
  {
    q: 'Does it change the model?',
    a: 'No weights are modified. kvfold wraps the model’s cache-preparation hook so only that model’s generation cache stores compressed payloads; disabling restores it exactly.',
  },
  {
    q: 'Will my generation quality drop?',
    a: 'It depends on method, ratio, model and workload. On captured GPT-2 K/V, JoLT near 4× has relative errors of about 0.05 to 0.26 per tensor, and at 2× int8 beats it. Perplexity has not been measured; validate on your own model before rollout.',
  },
  {
    q: 'Does it work with vLLM?',
    a: 'VllmBridge.export_kv / import_kv save and restore compressed caches without needing vLLM installed; the Offload handler targets vLLM 0.19.x. Real vLLM/CUDA execution has not been verified.',
  },
  {
    q: 'What models are supported?',
    a: 'Decoder-only causal LMs with the supported model-scoped cache hook. GPT-2 is validated locally; broader model, long-context, and CUDA coverage remain release gates.',
  },
  {
    q: 'Is this the official paper code?',
    a: 'No. kvfold is an independent Python re-implementation of the algorithm by sachin. The theoretical results belong to the paper’s authors; cite the paper, not this repo.',
  },
];

export const footerLinks = {
  product: [
    { label: 'Methods', href: '?page=home#methods' },
    { label: 'How it works', href: '?page=home#how' },
    { label: 'Benchmarks', href: '?page=home#benchmarks' },
    { label: 'Integrations', href: '?page=home#integrations' },
  ],
  resources: [
    { label: 'Documentation', href: '?page=docs' },
    { label: 'Developer onboarding', href: '?page=onboarding' },
    { label: 'API reference', href: '?page=docs#api' },
    { label: 'Examples', href: '?page=examples' },
  ],
  community: [
    { label: 'GitHub', href: 'https://github.com/sachncs/kvcompress' },
    { label: 'Issues', href: 'https://github.com/sachncs/kvcompress/issues' },
    { label: 'Discussions', href: 'https://github.com/sachncs/kvcompress/discussions' },
    { label: 'Release notes', href: 'https://github.com/sachncs/kvcompress/releases' },
  ],
  legal: [
    { label: 'License (Apache-2.0)', href: 'https://github.com/sachncs/kvcompress/blob/master/LICENSE' },
    { label: 'Security', href: '?page=onboarding#security' },
    { label: 'Code of Conduct', href: 'https://github.com/sachncs/kvcompress/community' },
    { label: 'Contributing', href: '?page=onboarding#contributing' },
  ],
} as const;
