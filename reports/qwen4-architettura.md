# Qwen4-35B-A3B: architettura (dalla GGUF unsloth e da llama.cpp)

Fonti: header di `unsloth/Qwen4-35B-A3B-GGUF` (letto con `tools/gguf_inspect.py`) e
`src/models/qwen4exp.cpp` di llama.cpp master (commit 8b8de44, 4 dic 2026, PR #33626).
Nome dell'architettura nella GGUF: `qwen4exp`. Questa nota è la specifica di `engine/qwen4/`.

## Numeri

| | |
|---|---|
| layer | 40 + 1 MTP (`block_count` 41, il blocco 40 è `nextn`) |
| hidden | 2048, vocab 248320, rms eps 1e-6 |
| schema | 3 × Gated DeltaNet + 1 × attention (layer 3, 7, …, 39) |
| DeltaNet | 16 teste QK, 32 teste V, dim 128, conv kernel 4 (come Qwen3.5) |
| attention | 16 teste Q, 2 KV, head dim 256, RoPE sui primi 64 dim, θ = 1e7 |
| MoE | 256 esperti, 8 attivi + 1 condiviso, dim 512, in **tutti** i 40 layer |
| hyper-connections | 4 flussi residui, rango 256 |
| PLE n-gram | una tabella 128 × 160M righe, usata solo al layer 1 |
| QSA indexer | 4 teste × 128, blocchi da 4 token, budget 2048 token |

## Flusso di un token

```
e = token_embd[t]                       # IQ4_NL [248320, 2048]
R = 4 copie di e                        # residuo largo [4, 2048]
per ogni layer i:
    if i == 1: R = PLE(R)               # n-gram, vedi sotto
    x, inj = HC_mix(R, hc_attn_*)       # 4 flussi -> 1
    y = DeltaNet(x) se lineare, altrimenti Attention(x)
    R = R + (2·sigmoid(inj))[:, None] * y   # HC_combine
    x, inj = HC_mix(R, hc_ffn_*)
    y = MoE(x)
    R = R + (2·sigmoid(inj))[:, None] * y
x, _ = HC_mix(R, output_hc_*)           # niente output_norm: è questo
logits = output.weight @ x              # Q6_K
```

Non ci sono `input_layernorm` / `post_attention_layernorm`: la norma è dentro HC_mix.
Il converter ha già fatto `1 + w` su tutti i gamma delle RMSNorm: nella GGUF sono moltiplicatori diretti.

### HC_mix (hyper-connection, `build_hc_mix`)
```
xn   = rmsnorm(R, per flusso) * norm_w[4, 2048]         -> appiattito [8192]
lo   = (down_inject @ xn) / 4                            # [260] = 256 low-rank + 4 inject
inj  = lo[256:]                                          # [4]
gate = up @ silu(lo[:256])                               # [8192]
x    = mean_s( xn[s] * sigmoid(gate[s]) )                # [2048]
```
Per la testa finale (`output_hc_*`) non c'è inject: `down` è [256, 8192].

### DeltaNet (`build_layer_attn_linear`)
Come Qwen3.5, con tre differenze di forma:
- `attn_qkv_gate` unico [12288, 2048]: righe 0..8191 = qkv (q 2048 | k 2048 | v 4096), righe 8192.. = z (4096).
- `ssm_beta_alpha` [64, 2048]: righe 0..31 = beta, 32..63 = alpha.
- `ssm_a` è già `-exp(A_log)`: `g = softplus(alpha + dt_bias) * ssm_a`.
- **Uscita: `rmsnorm(o) * sigmoid(z)`**, non silu (unica differenza numerica da Qwen3.5).

### Attention (`build_layer_attn`)
- `attn_q` [8192, 2048] = per testa [q 256 | gate 256] interlacciati.
- q_norm / k_norm (RMS su 256), RoPE IMRoPE: con solo testo le tre posizioni coincidono, quindi è la RoPE
  neox standard sui primi 64 dim (come Qwen3.5).
- `out = attn_output @ (attn(q,k,v) * sigmoid(gate))`, scala 1/sqrt(256).

### QSA: sparse attention (`build_qsa_sel`)
- Chiave indexer per cella: `k_raw = indexer.k_proj @ x` (BF16 [128, 2048]), salvata **senza** norma né RoPE.
- I token sono raggruppati in blocchi da 4 dall'inizio della sequenza. Chiave del blocco =
  media delle 4 `k_raw` → rmsnorm(`indexer.k_norm`) → RoPE alla posizione del primo membro.
- Query: `indexer.q_proj @ x` → 4 teste × 128 → rmsnorm → RoPE alla posizione del token.
- Punteggio di un blocco = Σ_teste relu(q_h · k_blocco) / sqrt(128).
- Un blocco è visibile se finisce al token o prima. Si prendono i migliori min(n_blocchi, 512) visibili,
  più la "coda": le (pos+1) % 4 celle del blocco incompleto del token (lui compreso).
- L'attention è densa ma solo su quelle celle.
- **Fino a ~2048 token di contesto (512 blocchi) vengono presi tutti: QSA = attention causale piena.**
  Primo passo: attention piena; l'indexer serve solo oltre 2k token.

### MoE (`build_layer_ffn`)
```
p = softmax(ffn_gate_inp @ x)            # F32 [256, 2048]
top-8 di p, pesi rinormalizzati a somma 1
y = Σ w_e · down_e(silu(gate_e x) * up_e x)
y += sigmoid(ffn_gate_inp_shexp · x) * shexp(x)   # esperto condiviso, gate scalare
```
Esperti nella GGUF: `ffn_{gate,up}_exps` [256, 512, 2048], `ffn_down_exps` [256, 2048, 512].
Ogni esperto è un blocco contiguo dentro il tensore: si legge dall'SSD solo quello che serve.

### PLE n-gram (`build_inp_ple`, `build_ple`), solo layer 1
Hash (lato CPU, uint64):
```
ctx = [t_p, t_{p-1}, t_{p-2}]       # un EOS (248044) nella finestra azzera ciò che c'è prima; mancanti = EOS
per n in (2, 3):  mixed = XOR_j (ctx[j] * mult[j])          mult = ple.layer_multipliers
    per 8 teste g:  row = mixed % head_vocab[h] + head_offset[h]     h = (n-2)*8 + g
emb = concat delle 16 righe da 128      # [2048], tabella per_layer_token_embd (secondo file GGUF)
```
Poi:
```
key   = ple_key @ emb   -> [4, 2048], rmsnorm per flusso * ple_norm_key
query = rmsnorm(R per flusso) * ple_norm_query
s     = Σ(key*query) / sqrt(2048)                       # uno per flusso
gate  = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
gated = (ple_value @ emb)[None] * gate                  # [4, 2048]
c     = conv causale depthwise su rmsnorm(gated)*ple_norm_conv, kernel 4, dilatazione 3, poi silu
R     = R + gated + c
```
La conv ha bisogno di uno stato: le ultime 9 righe (3 × 3) di 8192 valori.

### MTP (blocco 40)
`res = eh_proj @ [enorm(emb(t)) ×4 ; hnorm(R_finale)]`, poi un blocco attention+MoE con HC, poi
`nextn.hc_head_*` e lo stesso `output.weight`. Da fare per ultimo: con il 9B la MTP costava +10–25% di J/token.

## Pesi e memoria (UD-Q4_K_XL)

- File 1 (24.7 GB): tutto tranne la tabella PLE. File 2 (11.5 GB): solo la tabella PLE, IQ4_NL.
- La tabella PLE si legge a righe (16 × 72 byte per token): resta su SSD in mmap.
- Formati da supportare con kernel propri: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL (+ BF16, F16, F32 banali).

## Varianti a confronto (file 1, senza tabella PLE)

| variante | esperti routed | resto (denso) | un esperto | formati |
|---|---|---|---|---|
| UD-IQ2_M | 12.9 GB | 2.16 GB | 1.07–1.77 MB | IQ3_XXS, IQ3_S, IQ2_S, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL |
| UD-Q3_K_XL | 16.6 GB | 2.76 GB | 1.49–1.77 MB | Q4_K, IQ3_S, IQ4_XS, Q6_K, Q8_0, IQ4_NL |
| **UD-Q4_K_XL** | 21.9 GB | 2.76 GB | 1.90–2.30 MB | Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL |
| UD-Q5_K_XL | 24.8 GB | 3.03 GB | 2.30–2.58 MB | Q5_K, Q6_K, Q8_0 |

Letture per token (UD-Q4_K_XL, stima): ~2.4 GB di parte densa + 8 × 40 × ~2.1 MB = ~0.7 GB di esperti,
circa 3.1 GB contro i ~5 GB di qvex-q4 sul 9B.
