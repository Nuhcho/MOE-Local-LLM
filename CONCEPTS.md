# Concepts: how LLMs work, Mixture-of-Experts, adapters and NF4

This file explains all the background you need for `moeprefetch`, from scratch. It starts
with the basic building blocks (numbers, matrices, memory), explains how an LLM turns text
into the next word, and then covers the parts this project changes: Mixture-of-Experts, the
per-model adapters and NF4 quantization.

All examples use **Qwen1.5-MoE-A2.7B**, the main test model. For how the code is organized,
see `ARCHITECTURE.md`. Every formula is followed by a table that explains each symbol.

---

## 0. How to read the notation

| Notation | Meaning |
|---|---|
| `[V × H]` | The shape of a matrix: V rows and H columns. `[H]` is a vector of H numbers. |
| `A · B` | Matrix multiplication (section 1.3), or plain multiplication between two numbers. |
| `⊙` | Elementwise multiplication: multiply two equally long vectors entry by entry. |
| `sum_j` or `Σ_j` | Add up the expression for every value of j. |
| `exp(a)` | e (≈ 2.718) to the power of a. Always positive. |
| `x_i` | Entry number i of a vector x. |
| `a_g` | A value that belongs to group g. The letter after `_` is a label, not a power. |
| `abs(w)` | The absolute value of w: its size without the sign, e.g. abs(−0.3) = 0.3. |
| `⌊a⌋`, `⌈a⌉` | a rounded down, a rounded up. |
| `B`, `GB`, `GiB` | Bytes, 10⁹ bytes, 2³⁰ bytes (≈ 1.074 GB). |

---

## 1. The building blocks

### 1.1 Numbers: dtypes
A model is millions or billions of numbers (**weights** or **parameters**). The format each
number is stored in is its **dtype**:

| Dtype | Bits | Notes |
|---|---|---|
| float32 (fp32) | 32 | 1 sign bit, 8 exponent bits, 23 mantissa bits. Very precise. Used for tests and for sensitive steps like softmax. |
| bfloat16 (bf16) | 16 | 1 sign, 8 exponent, 7 mantissa. Same range as fp32, less precision. The usual format for LLM weights. Qwen's checkpoint is bf16. |
| float16 (fp16) | 16 | 1 sign, 5 exponent, 10 mantissa. More precise than bf16 but a smaller range. |
| NF4 | 4 | One of 16 fixed levels plus a shared scale per group of 64 weights (section 5). |

Fewer bits mean a smaller model and faster loading, but less precise numbers.

### 1.2 Vectors, matrices and tensors
* A **vector** is a list of numbers, e.g. one token's representation: 2048 numbers.
* A **matrix** is a grid of numbers, e.g. a weight matrix `[2048 × 1408]`.
* A **tensor** is the general name for an n-dimensional array (a vector is 1-D, a matrix is
  2-D). PyTorch, the library this project uses, stores everything as tensors.

### 1.3 Matrix multiplication (matmul)
Almost all of a model's work is multiplying a weight matrix by a vector:

```
y = W · x          y_r = sum_c W[r, c] · x_c      for every row r
```

| Symbol | Meaning |
|---|---|
| `W` | A weight matrix of shape [m × n] (m rows, n columns). |
| `x` | The input vector, n numbers long. |
| `y` | The output vector, m numbers long. |
| `r` | A row number, 0 … m−1. |
| `c` | A column number, 0 … n−1. |
| `W[r, c]` | The weight in row r, column c. |

Each output number is a weighted sum of all the inputs. It costs m·n multiply-adds and has to
**read all m·n weights**. That last part is what makes generation slow (section 2.7).

**Example** with a tiny [3 × 2] matrix:

```
W = [ 1   2 ]        x = [ 2 ]        y_0 = 1·2 + 2·1    =  4
    [ 0  -1 ]            [ 1 ]        y_1 = 0·2 + (−1)·1 = −1
    [ 3   1 ]                         y_2 = 3·2 + 1·1    =  7       so  y = [4, −1, 7]
```

In Qwen the same thing happens with matrices like [1408 × 2048]: 2.9 million multiply-adds for
one vector.

### 1.4 Where the numbers live: memory
| Memory | Size on the dev PC | Speed to the GPU | Notes |
|---|---|---|---|
| VRAM (GPU memory) | 12 GB | ~500 GB/s (read by the GPU itself) | The GPU can only compute on data that is here. |
| RAM (system memory) | 64 GB | ~25 GB/s over PCIe | Data must be copied to VRAM first. **Pinned** RAM is locked in place so the GPU can copy from it directly and asynchronously. |
| SSD (NVMe) | 2 TB | ~7 GB/s | Data must be read into RAM, then copied to VRAM. |

* **PCIe:** the connection between the CPU/RAM and the GPU.
* **Each step down is much slower.** That is why this project keeps the most-used weights in
  VRAM and the rest in RAM or on the SSD.

---

## 2. How a (decoder-only) LLM works

### 2.1 Tokens and the tokenizer
An LLM never sees text. A **tokenizer** splits the text into **tokens** (whole words or
pieces of words) and replaces each with its integer **id**:

```
"The capital of France is"  ->  [785, 6722, 315, 9625, 374]
```

The real Qwen tokens for that sentence:

| Position | Token text | Token id |
|---|---|---|
| 0 | `The` | 785 |
| 1 | `␣capital` | 6722 |
| 2 | `␣of` | 315 |
| 3 | `␣France` | 9625 |
| 4 | `␣is` | 374 |

`␣` marks a leading space: " France" (with a space) and "France" (without) are different
tokens.

* **Vocabulary:** the fixed list of all tokens the model knows. Qwen has V = 151,936.
* **Why pieces of words:** common words get their own token, and rare words are split into
  pieces, so any text can be written with a fixed vocabulary.

### 2.2 The embedding table
The model can't do math on an id like 9625, so the first step turns each id into a vector:

* The **embedding table** is a matrix with **one row per token in the vocabulary**:
  shape `[V × H] = [151,936 × 2048]` for Qwen.
* **Embedding** a token means **looking up its row**: token 9625 ("France") becomes row 9625,
  a vector of H = 2048 numbers. No arithmetic happens; it is a table lookup.
* The rows are learned during training. Tokens with similar meanings end up with similar
  vectors.
* Size for Qwen: 151,936 × 2048 = 311 M numbers = 622 MB in bf16.

**Real example from Qwen's embedding table** (the first 8 of the 2048 numbers in each row):

```
row  9625  " France"  [ 0.0141,  0.0095, -0.0121,  0.0025,  0.0012,  0.0121,  0.0045,  0.0019, ... ]
row 12095  " Paris"   [ 0.0219,  0.0271, -0.0212, -0.0299, -0.0021,  0.0153,  0.0084,  0.0272, ... ]
row 43096  " banana"  [ 0.0220, -0.0079, -0.0043, -0.0026, -0.0267,  0.0045,  0.0096, -0.0150, ... ]
```

* Each row has 2048 small numbers, mostly between −0.06 and +0.06.
* A single number means nothing on its own. The meaning is in the **pattern** across all 2048.
* **Similar words have similar rows.** One way to measure this is the cosine similarity,
  which compares the directions of two vectors:

```
cos(a, b) = (a · b) / ( norm(a) · norm(b) )          a · b = sum_i a_i · b_i
```

| Symbol | Meaning |
|---|---|
| `a`, `b` | Two vectors of the same length (here two embedding rows, 2048 numbers each). |
| `a · b` | The dot product: multiply entry by entry, then add everything up. |
| `norm(a)` | The length of a: `sqrt(sum_i a_i²)`. |
| `cos(a, b)` | 1 = same direction, 0 = unrelated, −1 = opposite. |

Toy example: a = [1, 2, 0, −1] and b = [2, 3, 1, 0] give a · b = 8, norm(a) = 2.449,
norm(b) = 3.742, so cos = 8 / (2.449 · 3.742) = 0.873: quite similar.

Real values measured on Qwen's embedding table:

| Pair | Cosine similarity |
|---|---|
| " France" – " Germany" | 0.398 |
| " cat" – " dog" | 0.366 |
| " France" – " Paris" | 0.316 |
| " Paris" – " Berlin" | 0.271 |
| " banana" – " apple" | 0.202 |
| " France" – " banana" | 0.024 |
| " cat" – " Germany" | −0.005 |

Countries are close to countries, animals to animals, fruit to fruit, and unrelated words are
near 0. Nobody programmed this: training made it happen.

From here on, every token is a vector of H numbers. H is the **hidden size**.

#### Why is H = 2048?
H is a **design choice** (a "hyperparameter") made by the people who built the model, not
something derived from a formula. The reasons behind it:

* **Capacity vs cost.** A bigger H gives every token more numbers to store meaning in, but
  makes the model bigger and slower. Most matrices are [H × H] or [I × H], so doubling H
  roughly **quadruples** the attention weights (4 · H²) and doubles everything else.
* **Typical sizes:** GPT-2 small uses 768, small models like Qwen-1.8B use 2048, Llama-2-7B
  uses 4096 and Llama-2-70B uses 8192.
* **It must split evenly into attention heads:** H = heads × head size. Qwen:
  16 × 128 = 2048 (section 2.4).
* **GPUs like powers of two.** Matrix hardware (tensor cores) works in tiles of 16, 64 or 128
  numbers, so sizes like 2048 = 2¹¹ use it fully, with no wasted partial tiles.
* **Qwen1.5-MoE inherited it.** It was "upcycled" from the dense Qwen-1.8B model: the
  attention, embeddings and layer count (24) were kept, and the MLPs were turned into experts.
  Qwen-1.8B already used H = 2048.

### 2.3 The residual stream and the decoder layers
The model is a stack of identical **decoder layers** (Qwen: L = 24). Each token's vector
passes through all of them in order:

```
token ids
   |
   v
embedding table [V x H]: look up one row per token  ->  h, one vector of H numbers per token
   |
   v
decoder layer 1:   h = h + Attention( RMSNorm(h) )
                   h = h + MLP( RMSNorm(h) )
   |
   v
decoder layer 2 ... decoder layer 24  (the same structure, different weights)
   |
   v
final RMSNorm  ->  lm_head [V x H]  ->  logits: one score per vocabulary token
```

| Symbol | Meaning |
|---|---|
| `h` | The current vector of one token, H numbers. It is called the **hidden state**. |
| `Attention(…)` | The sub-block where tokens exchange information (section 2.4). |
| `MLP(…)` | The sub-block that processes each token on its own (section 2.5). |
| `RMSNorm(…)` | Rescales a vector to a standard size (below). |

* **Residual stream.** Each sub-block *adds* its result to h instead of replacing it
  (`h = h + …`). The running vector h is called the **residual stream**. Information from
  early layers flows straight through, and every layer makes a small correction. Because h
  changes slowly from layer to layer, moeprefetch can guess the next layers' experts from the
  current h (the lookahead predictor).
* **RMSNorm** rescales a vector before each sub-block, so the numbers stay in a stable range:

```
RMSNorm(x) = x / sqrt( mean(x²) + ε ) ⊙ w
```

| Symbol | Meaning |
|---|---|
| `x` | The input vector (H numbers). |
| `x²` | Every entry squared. |
| `mean(x²)` | The average of the squared entries. |
| `sqrt(…)` | The square root, so `sqrt(mean(x²))` is the vector's typical size (root mean square). |
| `ε` | A tiny constant (e.g. 0.000001) that prevents dividing by zero. |
| `w` | A learned vector of H scales, one per dimension. Every RMSNorm has its own. |

**Toy example** with H = 4 and w = [1, 1, 1, 1]:

```
x            = [ 3, −1, 0, 2 ]
mean(x²)     = (9 + 1 + 0 + 4) / 4 = 3.5
sqrt(3.5)    = 1.871
RMSNorm(x)   = x / 1.871 = [ 1.604, −0.535, 0.000, 1.069 ]
```

The direction stays the same; only the size changes, so the typical entry is about 1.

**The real residual stream of the token " is"** in "The capital of France is", measured in
Qwen (the size is `norm(h)`, the vector's length):

| Point in the model | First 4 of the 2048 numbers | Size `norm(h)` |
|---|---|---|
| Embedding (before layer 1) | 0.0059, 0.0035, 0.0135, 0.0017 | 0.46 |
| After layer 1 | 0.0062, 0.0076, 0.0103, 0.0093 | 1.19 |
| After layer 24 (the last) | −1.83, 2.45, 1.69, −0.34 | 141.3 |

Every layer adds its correction to the same vector, so it grows from 0.46 to 141 over 24
layers. This is why every sub-block starts with RMSNorm: it brings the input back to a
standard size.

### 2.4 Attention
Attention is the only place where a token can use information from **other** tokens. That is
how "France" earlier in the sentence influences the next word.

**Step 1: projections.** For every token, three matrices turn its (normalized) vector into a
**query**, a **key** and a **value**:

```
q = W_q · x        k = W_k · x        v = W_v · x
```

| Symbol | Meaning |
|---|---|
| `x` | The token's normalized hidden vector (H numbers). |
| `W_q`, `W_k`, `W_v` | Learned projection matrices, each [H × H] in Qwen. |
| `q` | The query: "what am I looking for?" |
| `k` | The key: "what do I contain?" |
| `v` | The value: "what do I pass on if someone attends to me?" |

**Step 2: heads.** q, k and v are each split into **heads**: Qwen splits 2048 numbers into
16 heads of d = 128. Each head runs attention on its own, so different heads can track
different relationships, like grammar or which noun a pronoun refers to.

**Step 3: attention per head.**

```
attention(q, K, V) = softmax( q · Kᵀ / sqrt(d) ) · V
```

| Symbol | Meaning |
|---|---|
| `q` | The current token's query for this head (d numbers). |
| `K` | The keys of all tokens so far, one row per token: [n × d]. |
| `V` | Their values, one row per token: [n × d]. |
| `n` | The number of tokens so far. |
| `Kᵀ` | K transposed (rows become columns), so `q · Kᵀ` gives one score per token. |
| `d` | The head dimension (128). Dividing by sqrt(d) keeps the scores in a stable range. |
| `softmax` | Turns the n scores into n weights that are positive and add up to 1 (section 2.6). |

The result is a weighted average of the value vectors: tokens whose key matches the query
contribute most.

**Toy example** with one head of d = 2 and three tokens so far:

```
q  = [1, 0]                         (the current token's query)
K  = [1, 0]   token A               V = [1, 0]   token A
     [0, 1]   token B                   [0, 1]   token B
     [2, 0]   token C                   [0, 2]   token C

scores  = q · Kᵀ / sqrt(2) = [ 1, 0, 2 ] / 1.414   = [ 0.707, 0.000, 1.414 ]
exp     =                                            [ 2.028, 1.000, 4.113 ]   (sum 7.141)
weights = exp / 7.141                              = [ 0.284, 0.140, 0.576 ]
output  = 0.284·[1, 0] + 0.140·[0, 1] + 0.576·[0, 2] = [ 0.284, 1.292 ]
```

Token C's key points most in the query's direction, so it gets the largest weight (58%) and
its value dominates the output. Token B's key is unrelated (score 0) and gets only 14%.

* **Causal mask:** a token may only look at itself and **earlier** tokens, never later ones.
  The model generates left to right, so it must not peek at the future.
* **RoPE (rotary position embedding):** attention by itself doesn't know the word order. RoPE
  rotates each q and k by an angle that depends on the token's position, so the score
  between two tokens depends on how far apart they are.
* **Output projection:** the heads' results are joined back into one vector of H numbers and
  multiplied by a fourth matrix `W_o` [H × H]. The result is added to the residual stream.
* **KV heads:** some models share each key/value head between several query heads (grouped-
  query attention) to make the KV cache smaller. Qwen1.5-MoE doesn't: it has 16 query heads
  and 16 KV heads.

### 2.5 The MLP (feed-forward network)
The MLP processes each token on its own. It holds most of a dense model's parameters, and
much of the model's "knowledge" seems to be stored there. Modern models use a **SwiGLU** MLP:

```
MLP(x) = W_down · ( SiLU(W_gate · x) ⊙ (W_up · x) )
SiLU(a) = a · sigmoid(a)          sigmoid(a) = 1 / (1 + exp(−a))
```

| Symbol | Meaning |
|---|---|
| `x` | The token's normalized hidden vector (H numbers). |
| `H` | The hidden size (2048 for Qwen). |
| `I` | The intermediate size: the MLP's inner width. |
| `W_gate` | [I × H] matrix. `SiLU(W_gate · x)` decides how much of each of the I inner features passes through. |
| `W_up` | [I × H] matrix. `W_up · x` computes the I inner features themselves. |
| `⊙` | Multiplies the gate and the features entry by entry. |
| `W_down` | [H × I] matrix. Shrinks the I features back to H numbers. |
| `SiLU`, `sigmoid` | Activation functions. They make the MLP non-linear, so it can learn more than a plain matrix multiplication. sigmoid squashes any number into the range 0 to 1. |

An MLP has `3 × H × I` weights: W_gate, W_up and W_down.

**The shapes, step by step, for one Qwen expert** (H = 2048, I = 1408):

```
x                                  2048 numbers     the token's normalized vector
W_gate · x                         1408 numbers     [1408 × 2048] · 2048
SiLU(W_gate · x)                   1408 numbers     each entry squashed (below)
W_up · x                           1408 numbers     [1408 × 2048] · 2048
SiLU(...) ⊙ (W_up · x)             1408 numbers     entry by entry
W_down · (...)                     2048 numbers     [2048 × 1408] · 1408, back to the hidden size
```

What SiLU does to a few numbers: SiLU(−2) = −0.238, SiLU(0) = 0, SiLU(1) = 0.731,
SiLU(3) = 2.858. Negative inputs are pushed toward 0, and positive ones pass almost unchanged.
That's why it acts like a gate: features with a negative gate value are mostly switched off.

### 2.6 From the last layer to the next token
After the last layer, the final RMSNorm runs, and the **lm_head** turns the token's vector
into one score per vocabulary token:

```
z = W_lm · RMSNorm(h)                         W_lm: [V × H]
p(next = v) = exp(z_v) / sum_j exp(z_j)
```

| Symbol | Meaning |
|---|---|
| `h` | The last token's hidden vector after layer 24. |
| `W_lm` | The lm_head matrix: one row per vocabulary token. It looks like the embedding table, and some models even reuse the same matrix (tied embeddings). Qwen has a separate one. |
| `z` | The **logits**: V raw scores, one per possible next token. |
| `v` | One candidate token. |
| `z_v` | The score of token v. |
| `j` | Runs over all V tokens. |
| `p(next = v)` | The probability that v comes next. The step from z to p is **softmax**: exp makes every score positive, and dividing by the sum makes them add up to 1. |

**Toy softmax** over 4 tokens with logits z = [2, 1, 0, −1]:

```
exp(z) = [ 7.389, 2.718, 1.000, 0.368 ]       sum = 11.475
p      = exp(z) / 11.475 = [ 0.644, 0.237, 0.087, 0.032 ]       (adds up to 1)
```

A logit 1 higher means a probability e ≈ 2.7 times higher.

**Real predictions from Qwen** (the 5 most likely next tokens):

| Prompt | Top 5 next tokens (probability) |
|---|---|
| `The capital of France is` | `␣______` 27.6%, `____` 16.7%, `␣Paris` 10.1%, `␣__` 10.1%, `␣____` 6.2% |
| `Q: What is the capital of France?` + newline + `A:` | `␣Paris` 55.1%, `␣The` 29.5%, `␣` 2.3%, `␣I` 0.9%, `␣A` 0.8% |

The first result looks wrong but isn't. Qwen1.5-MoE is a **base model**: it learned to
continue internet text, and "The capital of France is ___" is very often a fill-in-the-blank
quiz. Framed as a question and answer, it answers Paris. That's why the benchmark prompts use
the Q/A format.

**Choosing the token:**
* **Greedy:** always take the token with the highest probability. The output is
  deterministic, which is why benchmarks use it.
* **Sampling:** pick randomly, weighted by p. A **temperature** T reshapes p first:

```
p_T(v) = exp(z_v / T) / sum_j exp(z_j / T)
```

| Symbol | Meaning |
|---|---|
| `T` | The temperature. T < 1 makes the top tokens even more likely (safer); T > 1 flattens p (more random). T → 0 becomes greedy. |
| `p_T(v)` | The probability of token v after applying the temperature. |

The chosen token is appended to the text, and the model runs again for the next one.

### 2.7 Prefill, decode and the KV cache
* **Prefill:** the whole prompt is processed in one forward pass. All its tokens run in
  parallel, so this phase is limited by compute.
* **Decode:** after the prefill, each new token needs one forward pass of a single token.
* **The KV cache:**
  * Every new token's attention needs the keys and values of *all* earlier tokens.
  * Recomputing them every step would be wasteful, so each layer stores them: this is the
    **KV cache**.
  * It grows with every token:

```
bytes per token = 2 × L × Hkv × D × s
Qwen in bf16:     2 × 24 × 16 × 128 × 2 = 196,608 bytes = 192 KiB  (0.8 GB at 4K tokens)
```

| Symbol | Meaning |
|---|---|
| `2` | One key and one value are stored. |
| `L` | The number of layers (24). Each layer has its own cache. |
| `Hkv` | The number of key/value heads (16). |
| `D` | Numbers per head (128). |
| `s` | Bytes per number (bf16: 2). |

* **What limits decode speed:** each decode step does little math (one token) but must
  **read every weight it uses** from memory (section 1.3). Its speed is therefore set by
  memory bandwidth: where the weights live (VRAM, RAM or SSD) matters most. That is the whole
  point of this project.

---

## 3. Mixture-of-Experts (MoE)

### 3.1 The idea
* A **dense** model runs one big MLP in every layer for every token.
* An **MoE** model replaces that MLP with **E smaller MLPs**, called **experts**, plus a
  **router** that picks the best **k** of them for each token. Qwen has E = 60 and k = 4 in
  each of its 24 layers.
* Only the chosen experts run. The model therefore has *many* parameters (lots of knowledge)
  but only uses a few for each token (fast).

```
                    +--> expert 0   --+
                    +--> expert 1   --+
x  -->  router  ----+--> ...        --+-->  weighted sum  -->  y      (only the top k run)
     (scores all    +--> expert 59  --+
      E experts)
```

```
s = W_router · x
T = the k experts with the highest scores in s
y = sum over e in T of  w_e · expert_e(x)
```

| Symbol | Meaning |
|---|---|
| `x` | The token's normalized hidden vector entering the MoE block (H numbers). |
| `W_router` | The router's matrix, [E × H]: one row per expert. |
| `s` | The router scores (logits), one per expert (E numbers). |
| `E` | Experts per layer (60). |
| `k` | Experts used per token (4). |
| `T` | The set of the k chosen expert numbers. |
| `e` | One expert number, 0 … E−1. |
| `w_e` | How much expert e's output counts (section 3.2). |
| `expert_e(x)` | Expert e's output: a SwiGLU MLP (section 2.5) with its own W_gate, W_up and W_down. |
| `y` | The block's output (H numbers), added to the residual stream. |

**Real router decisions in Qwen**, for the last token of the prompt
`Q: What is the capital of France?` + newline + `A:`:

| Layer | First 4 router scores s (of 60) | Chosen experts | Their probabilities | Sum of the 4 |
|---|---|---|---|---|
| 1 | −4.40, −2.13, −4.47, −4.20 | 1, 6, 46, 35 | 0.111, 0.047, 0.041, 0.035 | 0.234 |
| 24 | −4.85, −5.26, −4.98, −4.19 | 58, 18, 20, 38 | 0.153, 0.061, 0.053, 0.050 | 0.316 |

* The router spreads probability over all 60 experts, and the 4 chosen ones get only 23–32% of
  it.
* Qwen1.5-MoE **doesn't rescale** the 4 weights to add up to 1 (section 3.2). The expert
  outputs are simply weighted by these small numbers, and the shared expert carries the rest.
* Another prompt picks different experts: for `The capital of France is`, layer 1 chooses
  39, 23, 3 and 2. Which experts are needed depends on the token and its context, which is
  why moeprefetch has to predict and cache them.

### 3.2 Routing order: `softmax_topk` vs `topk_softmax`
Models differ in the order of the two routing steps. This changes the weights, so the code
must match each model exactly.

**`softmax_topk`** (OLMoE, Qwen2-MoE, Mixtral): softmax over all E experts first, then keep the
top k. Some models then rescale the k weights so they add up to 1 (`norm_topk_prob`): Mixtral
always does, Qwen1.5-MoE doesn't.

```
p_e = exp(s_e) / sum_{j = 1..E} exp(s_j)          w_e = p_e                  (e in T)
with norm_topk_prob:                              w_e = p_e / sum_{j in T} p_j
```

**`topk_softmax`** (GraniteMoE): keep the top-k raw scores first, then softmax over just those
k. The weights always add up to 1.

```
w_e = exp(s_e) / sum_{j in T} exp(s_j)            (e in T)
```

| Symbol | Meaning |
|---|---|
| `s_e` | The router score of expert e. |
| `p_e` | Expert e's probability among all E experts. |
| `j` | Runs over the experts in the sum: all E, or only the chosen k. |
| `T` | The chosen top-k experts. |
| `w_e` | The final weight of chosen expert e. |

### 3.3 Shared experts
Qwen2-MoE also has a **shared expert**: one bigger MLP (I = 5632) that runs for *every* token,
next to the routed ones. A learned gate scales its output:

```
y = sum over e in T of  w_e · expert_e(x)   +   sigmoid(w_sg · x) · shared_expert(x)
```

| Symbol | Meaning |
|---|---|
| `w_sg` | A learned vector of H numbers. `w_sg · x` is one number. |
| `sigmoid(w_sg · x)` | A number between 0 and 1: how much of the shared expert's output to add for this token. |
| `shared_expert(x)` | A normal SwiGLU MLP with I = 5632. |

The shared expert learns what every token needs, so the routed experts can specialize.

### 3.4 Why MoE makes offloading possible
Qwen1.5-MoE's numbers: H = 2048, I = 1408 (routed expert), 5632 (shared expert),
V = 151,936, L = 24. An MLP has `3 × H × I` weights and attention has `4 × H²` (W_q, W_k, W_v
and W_o).

| Part | Calculation | Parameters |
|---|---|---|
| Routed experts | 24 layers × 60 experts × (3 × 2048 × 1408) | **12.5 B** |
| Shared experts | 24 × (3 × 2048 × 5632) | 0.83 B |
| Attention | 24 × (4 × 2048²) | 0.40 B |
| Embedding table + lm_head | 2 × 151,936 × 2048 | 0.62 B |
| **Total** | | **≈ 14.3 B** (≈ 28 GB in bf16) |

* **Most of the model is routed experts, and few are used per token.** 87% of the parameters
  are routed experts, but each token uses only 4 of 60 per layer: about 7% of them.
* **Resident weights:** everything that isn't a routed expert (attention, embedding table,
  lm_head, norms, routers, shared experts) is used for every token. That's about 1.9 B
  parameters, 3.7 GB in bf16, and it always stays in VRAM.
* **Experts are cached:** they live on the SSD, are cached in RAM and VRAM, and are copied to
  the GPU only when the router picks them, or earlier when a predictor guesses right.
* **What a token really needs:** the resident weights plus 96 experts (4 per layer × 24
  layers), not all 1440. A 28 GB model can therefore run on a 12 GB card. The price is the
  time spent copying experts that miss the VRAM cache.
* **Why caching works:** routing isn't random. Some experts are used much more than others,
  and consecutive tokens often reuse the same experts. That makes caching worthwhile and
  prediction possible.

---

## 4. Adapters (`moeprefetch/adapters.py`)

### 4.1 What problem they solve
* All supported MoE models do the same *math* (section 3), but each Hugging Face
  implementation names and stores things differently.
* Instead of `if model == ...` checks all over the code, **one `Adapter` per architecture**
  records the differences, and every other module asks the adapter.
* `get_adapter(config)` picks the right one from `config.model_type`, the model's type name in
  its `config.json` (e.g. `qwen2_moe`).

### 4.2 What an adapter knows

| Field / method | What it answers | Example |
|---|---|---|
| `moe_attr` | Which attribute of a decoder layer holds the MoE block. moeprefetch replaces that block with its own `OffloadedMoEBlock`. | `layer.mlp` (Qwen, OLMoE, Mixtral); `layer.block_sparse_moe` (Granite) |
| `router_attr` | The name of the router inside that block | `gate` (most); `router` (Granite) |
| `routing` | Softmax then top-k, or top-k then softmax (section 3.2) | `topk_softmax` for Granite only |
| `norm_topk_prob(config)` | Whether the k weights are rescaled to add up to 1 | always for Mixtral; a config flag otherwise |
| `has_shared_expert` | Whether there is a shared expert with a sigmoid gate (section 3.3) | Qwen2-MoE |
| `moe_layers(config)` | Which layers are MoE layers. Qwen can make some layers dense (`mlp_only_layers`, `decoder_sparse_step`). | all 24 for Qwen1.5-MoE |
| `num_experts(config)` | E, read from whichever config field the model uses | `num_experts` or `num_local_experts` |
| `expert_intermediate(config)` | The expert's inner width I | `moe_intermediate_size` or `intermediate_size` |
| `parse_expert_key(name)` | Whether a checkpoint tensor is an expert weight, and which (layer, expert, part) | see 4.3 |
| `renames`, `rename_resident(name)` | Regex renames from checkpoint names to the names transformers expects | Mixtral: `.block_sparse_moe.` becomes `.mlp.` |

### 4.3 Two checkpoint formats
A **checkpoint** is the set of files a model is distributed in (`*.safetensors` + config +
tokenizer). Every tensor in it has a name. Expert weights come in two layouts:

**Per expert:** one tensor per expert and part.

```
model.layers.3.mlp.experts.17.gate_proj.weight     [I x H]
model.layers.3.mlp.experts.17.up_proj.weight       [I x H]
model.layers.3.mlp.experts.17.down_proj.weight     [H x I]
```

Mixtral calls the same parts `w1` (gate), `w3` (up) and `w2` (down).

**Fused:** one 3-D tensor holds all experts of a layer (transformers 5.x and Granite, whose
names are `input_linear` and `output_linear`).

```
model.layers.3.mlp.experts.gate_up_proj            [E x 2I x H]   (gate rows first)
model.layers.3.mlp.experts.down_proj               [E x H x I]
```

* `parse_expert_key` recognizes both with two regular expressions and returns an
  `ExpertTensor` with the layer, the expert (None for fused tensors, which hold all E) and the
  part.
* The converter (`convert.py`) uses it to write every expert as one fixed-size record
  `[gate, up, down]` in `experts.bin`.
* Anything that isn't an expert weight is a **resident** weight and goes to
  `resident.safetensors`.

### 4.4 Adding a new architecture
1. Add an `Adapter(...)` entry to `ADAPTERS` with the model's `model_type`.
2. Fill in where the MoE block and router live, the routing order, any renames, and whether
   there's a shared expert.
3. If the tensor names don't match the two regular expressions, extend `_PER_EXPERT`,
   `_FUSED` and `_PART`.
4. Add a tiny config to `tests/conftest.py`. The equivalence tests then check the offloaded
   model against Hugging Face's own model.

---

## 5. NF4 quantization (`moeprefetch/quant.py`)

### 5.1 Why quantize
* **Experts are big.** One Qwen expert has 3 × 2048 × 1408 = 8.65 M weights: 17.3 MB in bf16.
  All 1440 are 23 GB.
* **Quantizing** stores each weight in fewer bits. With 4 bits instead of 16, every expert is
  ~3.5× smaller: more of them fit in VRAM and RAM, each miss copies less, and the SSD reads
  less.
* **The cost** is precision: 4 bits allow only 16 different values. The question is how to
  choose those 16 values well.

### 5.2 Plain int4 vs NF4
* **Plain int4** spaces its 16 levels *evenly* between the smallest and the largest weight.
* **But trained weights aren't spread evenly.** They roughly follow a **normal distribution**
  (a bell curve): most are close to 0 and only a few are large. Even spacing wastes levels on
  the rare large values and has too few where most weights are.
* **NF4 ("NormalFloat 4", from the QLoRA paper)** places its 16 levels at the **quantiles** of
  a normal distribution. A quantile cuts the bell curve into slices of equal probability, so
  each level covers about the same share of weights: levels are close together near 0 and
  far apart at the edges.

The 16 fixed levels (`NF4` in `quant.py`), numbered 0 to 15:

```
code:    0       1       2       3       4       5       6       7
level: -1.000  -0.696  -0.525  -0.395  -0.284  -0.185  -0.091   0.000

code:    8       9      10      11      12      13      14      15
level:  0.080   0.161   0.246   0.338   0.441   0.563   0.723   1.000
```

Zero is represented exactly. There are 7 negative and 8 positive levels.

### 5.3 Groups and absmax scaling
* The levels lie between −1 and 1, so weights must be scaled into that range first.
* One scale for a whole matrix would be ruined by a single large outlier: every other weight
  would be squeezed into a few levels near 0.
* So the weights are split into **groups of G = 64** consecutive weights, and each group gets
  its own scale, its **absmax** (absolute maximum):

```
for each group g of 64 weights:
    a_g    = max over the group of abs(w_i)                   stored as float32
    code_i = the number (0..15) of the NF4 level nearest to w_i / a_g

dequantize:   w'_i = a_g · NF4[code_i]
```

| Symbol | Meaning |
|---|---|
| `g` | One group of 64 consecutive weights. |
| `i` | One weight in that group. |
| `w_i` | The original weight. |
| `abs(w_i)` | Its absolute value. |
| `a_g` | The group's scale: its largest absolute weight. |
| `w_i / a_g` | The weight scaled into the range −1 to 1. |
| `NF4[c]` | Level number c from the table in 5.2. |
| `code_i` | The 4-bit number stored for weight i. |
| `w'_i` | The reconstructed weight used at compute time, an approximation of w_i. |

**Worked example:** a group whose largest weight (in absolute value) is 0.050, so a_g = 0.050.

| Original w | w / a_g | Nearest level | Code | Reconstructed w' | Error |
|---|---|---|---|---|---|
| 0.050 | 1.000 | 1.000 | 15 | 0.0500 | 0 |
| 0.012 | 0.240 | 0.246 | 10 | 0.0123 | 0.0003 |
| −0.003 | −0.060 | −0.091 | 6 | −0.0046 | 0.0016 |
| 0.000 | 0.000 | 0.000 | 7 | 0.0000 | 0 |

* The largest weight of each group maps to ±1, so it is always stored exactly.
* Every other weight's error is at most half the gap between two neighbouring levels, times
  a_g. Levels are close together near 0, where most weights are, so the *average* error is
  small.

### 5.4 Storage cost
* **Codes:** 4 bits each, so two codes share one byte. Packing them is `pack_nibbles` (a
  **nibble** is half a byte); the low nibble holds the even-numbered weight.
* **Scales:** one float32 (32 bits) per 64 weights = 32 / 64 = 0.5 extra bits per weight.
* **Total:** 4.5 bits per weight, against 16 for bf16.

```
record       = [ codes: numel / 2 bytes  |  scales: 4 × numel / 64 bytes ]
Qwen expert  : numel = 8,650,752  ->  4.33 MB codes + 0.54 MB scales = 4.64 MiB   (bf16: 16.5 MiB)
all experts  : 6.5 GiB instead of 23.2 GiB
```

| Symbol | Meaning |
|---|---|
| `record` | One expert's data in `experts.bin`: all its codes, then all its scales. |
| `numel` | The number of weights in one expert: 3 × H × I = 3 × 2048 × 1408. |
| `numel / 2` | Bytes of codes (two codes per byte). |
| `numel / 64` | The number of groups. |
| `4` | Bytes per float32 scale. |
| `MB`, `MiB` | 10⁶ bytes, 2²⁰ bytes. |

Groups never cross the boundary between gate, up and down, so each part can be dequantized on
its own.

### 5.5 How moeprefetch uses it
1. **Conversion, once:** `main.py convert ... --quant nf4` quantizes every expert from float32
   and writes the NF4 records. Resident weights stay in bf16: they are small and used for
   every token.
2. **Storage and caching:** the SSD, the RAM tier and the VRAM slots all hold the **packed
   4-bit records**, so every cache holds ~3.5× more experts.
3. **Compute:** when a layer needs an expert, `ExpertCache.get()` **dequantizes it on the GPU**
   into one reusable bf16 scratch buffer. It looks up each byte's two levels in a 256-entry
   table and multiplies each group by its scale. The normal bf16 matmuls then run on that
   buffer. This costs a little extra work per expert, needs no special 4-bit kernels, and
   gives bit-for-bit the same result on CPU and GPU.

### 5.6 What it costs in quality
Measured with `main.py suite` on Qwen1.5-MoE, NF4 compared with bf16 (see `ARCHITECTURE.md`
§14b):

| Measure | bf16 | NF4 |
|---|---|---|
| Expert storage | 23.2 GiB | 6.5 GiB |
| Questions right | 12 / 13 | 12 / 13 (the same ones) |
| Perplexity on bf16's text (lower is better, 1 is perfect) | 1.341 | 1.347 |
| Same most-likely next token as bf16 | 100% | 97.1% |
| Decode speed (all experts in RAM) | 14.2 tok/s | 16.1 tok/s |

* **Quality:** NF4 gives up almost none.
* **Speed:** the gain is small *when everything already fits in RAM*.
* **Where NF4 matters most:** when the bf16 experts don't fit in RAM. That's the case for
  bigger models like Mixtral, or for machines with less RAM, where it turns SSD reads into RAM
  hits.

---

## 6. Glossary

| Term | Meaning |
|---|---|
| Activation function | A non-linear function (SiLU, sigmoid) applied inside the MLP. Without one, stacked layers would collapse into a single matrix. |
| Attention | The sub-block where each token gathers information from earlier tokens (2.4). |
| bf16 | 16-bit floating-point format with fp32's range (1.1). |
| Checkpoint | The files a model ships in: weights (`*.safetensors`), `config.json`, tokenizer files. |
| Decode | Generating one token per forward pass after the prompt (2.7). |
| Decoder layer | One block of attention + MLP. LLMs stack many of them. |
| Dense model | A model that uses all its MLP weights for every token (opposite of MoE). |
| Dequantize | Turn stored low-bit codes back into normal numbers for computing (5.3). |
| Embedding table | `[V × H]` matrix with one learned vector per vocabulary token; looking up a row turns a token id into a vector (2.2). |
| Expert | One of the small MLPs in an MoE layer (3.1). |
| Forward pass | Running the model once over some tokens to get logits. |
| Head | One of the independent parallel attention computations in a layer (2.4). |
| Hidden size (H) | The length of each token's vector inside the model (2048 for Qwen). |
| Hidden state | The current vector of a token at some point in the model. |
| KV cache | Stored keys and values of earlier tokens so they aren't recomputed (2.7). |
| lm_head | The final `[V × H]` matrix that turns the last hidden state into logits (2.6). |
| Logits | Raw scores for every vocabulary token, before softmax. |
| Matmul | Matrix multiplication (1.3). |
| MLP / feed-forward network | The per-token sub-block of a layer (2.5). |
| MoE | Mixture-of-Experts: many expert MLPs, few used per token (3). |
| NF4 | 4-bit NormalFloat quantization (5). |
| Parameter / weight | One learned number of the model. |
| Perplexity | How surprised a model is by a text: `exp(average negative log-probability of each actual next token)`. 1 means it predicted every token with certainty. |
| Pinned memory | RAM locked in place so the GPU can copy from it directly and asynchronously (1.4). |
| Prefill | Processing the whole prompt in one forward pass (2.7). |
| Quantization | Storing weights in fewer bits (5). |
| Resident weights | Everything except routed experts; always kept in VRAM (3.4). |
| Residual stream | The running hidden vector each sub-block adds to (2.3). |
| RMSNorm | Rescales a vector to a standard size (2.3). |
| RoPE | Rotary position embedding: tells attention the token order (2.4). |
| Router | The small matrix that scores experts and picks the top k (3.1). |
| Safetensors | A safe, fast file format for storing tensors. |
| Shared expert | An MLP that runs for every token next to the routed experts (3.3). |
| Softmax | Turns scores into positive weights that add up to 1 (2.6). |
| Temperature | Controls how random sampling is (2.6). |
| Tensor | An n-dimensional array of numbers (1.2). |
| Token / tokenizer | A piece of text and the tool that splits text into them (2.1). |
| Top-k | Keep only the k highest-scoring items. |
| VRAM | The GPU's own memory (1.4). |
| Vocabulary (V) | All tokens the model knows (151,936 for Qwen). |
