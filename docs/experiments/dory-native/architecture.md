# Dory: observed storage and computation

Evidence: `inventory.json` and reference `src/models/dory.cpp` at
`8481bd0fde646c3f0423cd09320fe9b85b5fb0a5`. Shapes below are GGUF order,
contiguous dimension first. Do not infer dimensions from the model card.

## Actual checkpoint

- GGUF v3, 3,673,288,864 bytes, 507 tensors.
- Hidden width D=2560, FFN F=7168, vocabulary V=131072.
- 16 query heads, 4 KV heads, head dimension d=256. Query width Q=4096
  **differs from D**. KV width K=1024.
- 72 physical sublayers: 16 input, 40 recurrent, 16 output. These are
  alternating attention and FFN sublayers, not 72 conventional decoder blocks.
- Physical pattern is `S-S-S-*-` repeated nine times: S=sliding attention,
  *=full attention, -=FFN only. Window=1024. Maximum context=262144.
- Virtual execution length is 32 + 40*loops, with loops in 1..4.
  The checkpoint defaults to 4, not the model card recommendation of 2.
- RoPE is split-half (NeoX), not adjacent-pair. Profile 1 uses theta=1e7;
  profile 2 uses theta=1e4, independent of window selection.
- Scales: init_std=0.01769999973475933,
  alpha_init=0.05000000074505806, gate_init=50.59644317626953.
- BF16 embeddings and output head are independent; BF16 learned scales.
  Matrices are Q5_K or Q6_K, without re-quantization.

## Complete tensor roles

Global:

| Tensor | Shape |
|---|---|
| token_embd.weight | D,V |
| output.weight | D,V |
| output_scale.weight | V |

Every physical sublayer p has `blk.p.residual_alpha.weight` [D].
Each of 36 attention sublayers has:

| Suffix under blk.p. | Shape |
|---|---|
| attn_q.weight | D,Q |
| attn_k.weight | D,K |
| attn_v.weight | D,K |
| attn_gate.weight | D,Q |
| attn_output.weight | Q,D |
| attn_qk_scale.weight | Q |
| attn_gate_scale.weight | Q |

Each of 36 FFN sublayers has:

| Suffix under blk.p. | Shape |
|---|---|
| ffn_gate.weight | D,F |
| ffn_up.weight | D,F |
| ffn_down.weight | F,D |
| ffn_gate_scale.weight | F |
| ffn_up_scale.weight | F |

Total: 3 + 36*8 + 36*6 = 507. No final RMSNorm weight.

## Forward equations

Let N(x)=x/sqrt(sum(x*x)+1e-6) along the contiguous vector dimension.
The reference implements this via RMSNorm(eps/n) times 1/sqrt(n).
This is not Inkling's L2 clipping or conventional learned RMSNorm.

Start with the token embedding, without an initial normalization. Preserve
the hidden state h_in at the end of input sublayers. At the start of **every**
recurrent pass, including the first, set h=N(h+h_in). Recurrent weights
remain shared; do not expand/copy tensors for each pass.

FFN:

```
g = (Wgate h) * (sqrt(D) * gate_scale)
u = (Wup h) * (sqrt(D) * up_scale)
b = Wdown N(silu(g) * u)
```

Attention:

```
q,k,v = Wq h, Wk h, Wv h
q,k = split_half_rope(q,k,position,profile_theta)
q = N_per_head(q) * (qk_scale * sqrt(d)/init_std)^2
k = N_per_head(k)
gate = sigmoid((Wgate h) * (gate_scale * sqrt(gate_init)/init_std)^2)
z = causal_GQA(q,k,v,scale=1/sqrt(d),window)
b = Wo N(z * gate)
```

Residual update for both types:

```
a = N(h)
b = N(b)
alpha = abs(residual_alpha * alpha_init/init_std)
h = N(a + (b-a)*alpha)
```

Normalize once more at the end of each recurrent pass. Final logits are
`(Wout h) * (output_scale/init_std)`, without a conventional final norm.

## KV semantics

Per-loop mode stores independent K/V per virtual attention sublayer.
Last-loop mode shares recurrent K/V by physical sublayer. During a token's
forward pass each loop overwrites that position; earlier positions retain
the final loop's K/V. The output block's slots remain distinct from recurrent
slots. Weight index and cache index are separate concepts.

For a chunk, the reference overwrites all positions in the current chunk
together; last-loop prefill can therefore depend on chunk partitioning.
Single-token decoding is the simplest well-defined initial oracle.

## Reusable Colibri primitives and limits

- `gguf.h`: checked metadata/tensor lookup, read-only positional Windows
  reads and BF16/F16/block decoding. No persistent weight conversion needed.
- `ggml_quants.h`: Q5_K, Q6_K, BF16 decoders; deterministic
  `gq_matmul_f32` over original packed rows. Integer activation quantization
  is a separate numerical regime, not an automatic correctness shortcut.
- `inkling.c`: `ink_wl`/`ink_sl` separate shared physical weights from virtual
  state in Inkling-2-Mini. Reuse the indexing principle, **not** its message
  gates, relative attention, convolutions or residual equations.
- `inkling2.h`: headwise normalization and sigmoid gating are useful
  precedents, but L2 clipping and block attention residuals are not Dory.
- `backend_cuda.h`/`backend_cuda.cu`: native GGUF block formats (`100+type`),
  tensor uploads, resident GEMM, RMSNorm, split-half RoPE, add, SwiGLU,
  device scratch management. Dory needs correctly scaled L2 normalization,
  learned normalized residual interpolation and Dory GQA/cache execution.
- `tools/gguf_import.py`: existing lossless link directory and tokenizer/chat
  template extraction. Add an actual validated Dory profile, not an alias.
- `family_registry.py`, `coli` and `openai_server.py`: inspect dispatch and
  engine framing before serving integration. An imported directory is not
  evidence of functional inference or tool calling.
