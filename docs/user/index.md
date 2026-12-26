# User guide

Everything needed to use `kvfold` without reading its source.

- [Installation](installation.md): requirements and extras.
- [Concepts](concepts.md): the KV cache, partial Tucker factors, the rotated
  residual and the allocator.
- [Compression methods](compression_methods.md): every registered method and
  when to use it.
- [Using the API](api.md): `Compression`, `Compressor`, payloads, the cache
  store, logging and errors.
- [Choosing a ratio](performance_guide.md): quality, speed and memory
  trade-offs, with measured numbers.
- [vLLM](vllm.md): exporting and importing compressed caches, and the offload
  handler.
- [Troubleshooting](troubleshooting.md) and [FAQ](faq.md).
- [Migrating from 0.2 to 0.3](migration.md).
