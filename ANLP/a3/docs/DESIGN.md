# Part A: Mamba and DeltaNet Hybrid Design

## 1. Features about the data

### 1.1 Each plaintext character maps to exactly one cipher token

- The plaintext uses 27 characters: space and the lowercase letters a to z.
- The ciphertext uses 81 characters, which split into two groups:
  - 63 **base** symbols: space, the digits, and upper and lowercase letters.
  - 18 **filler** symbols: `!'+,-./:;<=>?[]_{}`.

So if every base symbol is grouped with the filler that follows it (if there is one), each line splits into exactly as many tokens as its plaintext has characters.

### 1.2 The cipher depends on what came before

- Two lines that start with the same plaintext always start with the same ciphertext.
- Knowing only the cipher symbol at one position is not enough to decode it. You also need to know where in the line it is and roughly the previous 24 to 32 plaintext characters. With that context the cipher symbol pins down the plaintext character almost every time.
- There is no repeating period in the key, and the filler symbols carry no useful information.

### 1.3 Shared input layer

All four models (Transformer, Mamba, DeltaNet and Hybrid) use the same input layer. For each token it adds together:

- a learned embedding of the base symbol,
- a learned embedding of the filler (or "no filler"),
- a sinusoidal encoding of the distance from the start of the line,
- a sinusoidal encoding of the distance from the end of the line,
- a learned embedding of the line length (lines longer than 512 share the same entry and rely on the end-distance encoding instead).

All four models end the same way: a final normalisation layer, then a linear layer that scores the 27 possible plaintext characters, trained with cross-entropy loss.

---

## 2. Why Combine Mamba and DeltaNet

Both Mamba and DeltaNet avoid the cost of full attention by keeping a fixed-size memory that is updated one token at a time. They are good at different things, though.

### 2.1 Mamba

Mamba keeps a separate small memory for each channel. At every step it fades out part of the old memory and mixes in the new input, and how fast it fades depends on the input itself. Before this, a short convolution looks at the last four tokens.

- **Good at:** picking up local patterns, keeping track of position, and smoothly summarising recent context. Its fading memory naturally favours the last few dozen characters, which suits this cipher.
- **Weak at:** remembering many specific facts exactly over long distances, because everything gets squeezed into a memory that keeps fading.

### 2.2 DeltaNet

DeltaNet keeps a small key-value table (a matrix) for each head. When a new key arrives, it first erases whatever was previously stored under that key and then writes the new value. Reading is done by looking up a query in the table.

- **Good at:** exact lookup. Because old entries are overwritten instead of slowly fading, it can store and retrieve specific associations across a whole sequence.
- **Weak at:** it depends on having clean keys and queries to work with, and it has nothing like Mamba's per-channel fading for modelling smooth local context.

---

## 3. The Hybrid: `[M, M, D] × 3`

### 3.1 Layout

Two Mamba blocks have about the same number of parameters as one DeltaNet block with its feed-forward layer. The Hybrid therefore repeats a three-block stage three times: two Mamba blocks followed by one DeltaNet block with a SwiGLU feed-forward layer. That gives 9 blocks in total.

The idea is that the Mamba blocks build local features from the recent context, and the DeltaNet block then uses those features to look things up in its memory.

```
Input embedding (symbol + filler + start/end position + length)
   │
   ├─► Stage 1: Mamba ──► Mamba ──► DeltaNet + SwiGLU
   ├─► Stage 2: Mamba ──► Mamba ──► DeltaNet + SwiGLU
   ├─► Stage 3: Mamba ──► Mamba ──► DeltaNet + SwiGLU
   │
   └─► Final norm ──► Linear to 27 characters
```

### 3.2 Keeping the comparison fair

A Mamba block on its own is about half the size of a Transformer or DeltaNet layer. Giving every model the same number of layers would leave Mamba with half the parameters. Instead, every model gets roughly the same total number of parameters at width 256:

| Model | Layout | Parameters |
|---|---|---|
| **Transformer** | 6 layers of causal attention (8 heads, rotary positions) + SwiGLU | 5.27M |
| **Mamba** | 12 Mamba blocks (state size 16, convolution width 4) | 5.42M |
| **DeltaNet** | 6 layers of DeltaNet (4 heads, convolution width 4) + SwiGLU | 5.30M |
| **Hybrid** | 3 stages of Mamba, Mamba, DeltaNet + SwiGLU (9 blocks) | 5.36M |

---

## 4. Hypotheses

### H1A: The Hybrid is good at recalling a key from earlier in the line

To check that the models can learn a cipher at all, and to see which ones are good at recall, we build two synthetic ciphers from the same plaintext lines, with the same filler symbols added the same way. Every line is cut to its first 1,024 characters.

- **S0 (one fixed key):** every line is encrypted with the same repeating 8-character key. All four models should reach about 100% accuracy, which shows the whole pipeline works.
- **S1 (a new key per line):** every line gets its own random 8-character key, and a fixed, publicly known 8-character word is placed at the start of the line. The only way to find the key is to look back at how that known word was encrypted, so the model has to recall something from the start of the line, possibly hundreds of characters back.
- **Prediction on S1:** Hybrid at least as good as DeltaNet, and both better than Mamba. DeltaNet, Hybrid and the Transformer should stay accurate however far a character is from the start, while Mamba gets worse with distance.
- **Why:** DeltaNet can store the eight key letters exactly and look them up later. Mamba has to squeeze them into a memory that keeps fading. In the Hybrid, the Mamba blocks work out where a character sits in the 8-character cycle, and the DeltaNet block uses that to look up the right key letter.

### H1B: On the released cipher, no model beats the position baseline

This is the null hypothesis. If the ciphertext gives no usable information about the plaintext, then all four models will end up predicting the most common character for each line length and position. They would all score about the same as that simple baseline: 19.9% on validation and 18.7% on test.

### H2: The recurrent models scale better than the Transformer

We run each model on one line at a time at lengths 512, 2,048, 8,192 and 13,298.

- **Prediction:** Mamba, DeltaNet and the Hybrid do the same amount of work per character no matter how long the line is. At 8,192 characters and above they use less memory and run faster than the Transformer, whose work per character grows with the line length.
- **Why:** the recurrent models carry a fixed-size memory from one character to the next. Attention compares every character with every earlier one, so its total cost grows with the square of the length.
