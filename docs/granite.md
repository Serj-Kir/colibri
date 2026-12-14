# Granite — TwIL-8B and other Granite 4.x dense GGUFs

**TwIL-8B** ([webAI-Official/TwIL-8B](https://huggingface.co/webAI-Official/TwIL-8B), webAI non-commercial license 1.0)
is a reasoning fine-tune (GRPO) of IBM's granite-4.2-8b: a dense 8B transformer
(40 layers, hidden 4096, 32 heads / 8 KV heads, SwiGLU, NeoX RoPE at theta
10,000,000, 131072 context) with `<think>` reasoning and XML tool calls. The
author publishes GGUFs in the repository itself (`TwIL-8B-Q4_K_M-balanced.gguf`
5.35 GB, plus Q4_K_M/Q8_0/F16 "verbose" builds); colibri reads them in place.

## Run it

```bash
./coli import TwIL-8B-Q4_K_M-balanced.gguf     # writes config/tokenizer/gguf.json beside it
./coli chat --model ./TwIL-8B-Q4_K_M-balanced.colibri
./coli serve --model ./TwIL-8B-Q4_K_M-balanced.colibri   # OpenAI + Anthropic APIs, tools, thinking
```

Or through the one-step setup: `./start-here.sh --model twil-8b`.

`coli import` writes the model directory (mode link: the weights stay in the
GGUF where they are). The setup's `twil-8b` entry downloads the balanced
Q4_K_M and links it the same way.

## Engine notes

- `c/granite.c`. Every weight is mapped and read each token (a dense
  model has no experts to stream), so the page cache is the residency tier:
  5.3 GB of Q4_K_M weights want ~10 GB of RAM to stay resident, more with a long
  context's f32 KV cache. With a CUDA build (`make granite CUDA=1` in `c/`) and
  `COLI_CUDA=1`, the GGUF block matmuls run on the card instead (weights
  uploaded once as the file's blocks, activations host-side, per-matrix CPU
  fallback when the card cannot take a matrix); the setup offers that build
  when an NVIDIA card and toolkit are present. Measured on the balanced
  Q4_K_M with an RTX 2060 SUPER (8 GB, sm_75) and an i7-2600: 13.2 tok/s
  decode and 696-token prefill in 41 s on CUDA, against 0.36 tok/s and 1038 s
  on the CPU alone.
- One conversation at a time (`concurrent=1`): prompt tokens are matched
  against the resident history and only the new tail is prefilled.
- Context defaults to 4096 (`CTX` raises it; the file carries 131072). The KV
  cache is f32 at `kv_heads * head_dim` per layer, so 131072 tokens would
  need ~43 GB — raise `CTX` only with the RAM for it.
- Sampling defaults come from the GGUF's own `general.sampling` metadata
  (TwIL ships temp 1.0 / top_p 0.95); `COLI_TEMP` and `NUCLEUS` override in
  legacy chat. The gateway's reasoning effort maps onto the template's:
  `low` marks the last user turn, anything else thinks.
- Tool calls are the checkpoint's XML form
  (`<tool_call><function=..><parameter=..>values</parameter></function></tool_call>`),
  parsed and rendered by the gateway's granite template.

## Limits

- GGUF only, single file part set as published (split parts are read through
  the same mapping per part). CUDA is the only accelerator path (the GGUF
  block matmuls); there is no Vulkan or Metal backend yet.
- No logprobs/echo channel: requests asking for per-token logprobs are
  refused by the engine instead of answered with a hole.
