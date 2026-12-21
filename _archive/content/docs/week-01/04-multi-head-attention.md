---
title: "L4 — Multi-Head Attention"
weight: 40
---

# Multi-Head Attention

In the previous lecture, we worked through the computation of a single self-attention mechanism. Given an input sequence, we projected the embeddings into query, key and value vectors, calculated the attention weights and obtained a contextualized representation for each token.

There is, however, no particular reason why we should restrict ourselves to just one set of query, key and value projections.

## Why Multiple Attention Heads?

Consider the sentence:

> The animal didn't cross the street because it was too tired.

While constructing a representation for the word *it*, there are several relationships that could be useful.

- Its relationship with *animal*, which tells us what the pronoun refers to.
- Its relationship with *was*, which provides grammatical information.
- Its relationship with *tired*, which describes the state of the animal.

A single attention head produces one distribution of attention weights for a given query. Although it can attend to multiple tokens, it uses the same distribution to combine information across all dimensions of the value vectors.

What if we had multiple attention mechanisms, each learning its own projections and attending to the sequence differently?

This is the idea behind multi-head attention.

An analogy can be drawn with convolutional neural networks. Different convolutional filters learn to extract different features from the same input. Similarly, different attention heads can learn different ways of gathering information from the same sequence.

We do not explicitly assign grammatical or semantic tasks to individual heads. Whatever specialization occurs is learned during training, and not every head necessarily has an easily interpretable purpose.

## Independent Query, Key and Value Projections

Suppose we have a total of \(H\) attention heads.

Each head has its own set of trainable weight matrices.

{{< katex displayMode=true >}}
\begin{aligned}
\text{Head}_1 &: W_Q^{(1)}, W_K^{(1)}, W_V^{(1)} \\[8pt]
\text{Head}_2 &: W_Q^{(2)}, W_K^{(2)}, W_V^{(2)} \\[8pt]
&\;\vdots \\[8pt]
\text{Head}_H &: W_Q^{(H)}, W_K^{(H)}, W_V^{(H)}
\end{aligned}
{{< /katex >}}

Although every head receives the same input matrix, the projections can be different because the weight matrices are different.

For the head at index \(i\):

{{< katex displayMode=true >}}
\begin{aligned}
Q_i &= XW_Q^{(i)} \\[8pt]
K_i &= XW_K^{(i)} \\[8pt]
V_i &= XW_V^{(i)}
\end{aligned}
{{< /katex >}}

Each head then performs scaled dot-product attention independently.

{{< katex displayMode=true >}}
Z_i =
\operatorname{softmax}
\left(
\frac{Q_iK_i^\top}{\sqrt{d_k}}
\right)V_i
{{< /katex >}}

Since the projection matrices are different, the heads can produce different attention matrices and consequently different contextual representations.

## Dimensions of an Attention Head

The original Transformer uses an embedding dimension of 512 and eight attention heads.

Rather than giving every head a dimension of 512, the model dimension is divided equally among the heads.

{{< katex displayMode=true >}}
\begin{aligned}
d_{\text{model}} &= 512 \\[8pt]
H &= 8 \\[8pt]
d_k=d_v
&=\frac{d_{\text{model}}}{H}
=\frac{512}{8}
=64
\end{aligned}
{{< /katex >}}

The weight matrices for each head therefore have dimensions:

{{< katex displayMode=true >}}
W_Q^{(i)},W_K^{(i)},W_V^{(i)}
\in\mathbb{R}^{512\times64}
{{< /katex >}}

For an input sequence of length \(T\):

{{< katex displayMode=true >}}
X\in\mathbb{R}^{T\times512}
{{< /katex >}}

The corresponding projected matrices are:

{{< katex displayMode=true >}}
Q_i,K_i,V_i\in\mathbb{R}^{T\times64}
{{< /katex >}}

The attention computation within each head becomes:

{{< katex displayMode=true >}}
\begin{aligned}
Q_iK_i^\top &\in\mathbb{R}^{T\times T} \\[8pt]
A_i &\in\mathbb{R}^{T\times T} \\[8pt]
Z_i=A_iV_i &\in\mathbb{R}^{T\times64}
\end{aligned}
{{< /katex >}}

Each head produces a representation of dimension 64 for every token.

One thing to note is that we divide the embedding dimension, not the sequence length. All eight heads have access to the entire input sequence.

## Concatenating the Attention Heads

Once all heads have completed their attention computation, their outputs need to be combined.

This is done by concatenating the output representations along the feature dimension.

{{< katex displayMode=true >}}
Z_{\text{concat}} =
\operatorname{Concat}(Z_1,Z_2,\ldots,Z_H)
{{< /katex >}}

For eight heads, each producing 64 features per token:

{{< katex displayMode=true >}}
\begin{aligned}
Z_{\text{concat}}
&\in\mathbb{R}^{T\times(8\times64)} \\[8pt]
&\in\mathbb{R}^{T\times512}
\end{aligned}
{{< /katex >}}

We have effectively recovered the original model dimension.

### Example

Suppose we have two tokens and two attention heads, with each head producing a two-dimensional representation.

{{< katex displayMode=true >}}
Z_1 =
\begin{bmatrix}
1&2\\
5&6
\end{bmatrix}
\qquad
Z_2 =
\begin{bmatrix}
3&4\\
7&8
\end{bmatrix}
{{< /katex >}}

Concatenating them gives:

{{< katex displayMode=true >}}
Z_{\text{concat}}=
\begin{bmatrix}
1&2&3&4\\
5&6&7&8
\end{bmatrix}
{{< /katex >}}

Notice that concatenation increases the number of columns but leaves the number of rows unchanged.

We still have two tokens, but each token now contains features collected by both attention heads.

## Output Projection

Simply concatenating the heads would leave their individual representations next to each other without allowing their features to interact.

We therefore introduce another trainable matrix, known as the output projection matrix.

{{< katex displayMode=true >}}
W_O\in\mathbb{R}^{Hd_v\times d_{\text{model}}}
{{< /katex >}}

The concatenated representation is multiplied by this matrix.

{{< katex displayMode=true >}}
Z=Z_{\text{concat}}W_O
{{< /katex >}}

For the original Transformer:

{{< katex displayMode=true >}}
\underbrace{Z_{\text{concat}}}_{T\times512}
\underbrace{W_O}_{512\times512}
=
\underbrace{Z}_{T\times512}
{{< /katex >}}

The output projection allows information obtained by different heads to be mixed together.

It is worth distinguishing the output projection from the value projection. The value projection operates before attention is computed, whereas the output projection operates after the attention heads have been combined.

## The Multi-Head Attention Equation

Putting everything together, we obtain:

{{< katex displayMode=true >}}
\begin{aligned}
\operatorname{head}_i
&=
\operatorname{Attention}
(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)})
\\[12pt]
\operatorname{MHA}(X)
&=
\operatorname{Concat}
(\operatorname{head}_1,\ldots,\operatorname{head}_H)W_O
\end{aligned}
{{< /katex >}}

Where:

{{< katex displayMode=true >}}
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
{{< /katex >}}

For a sequence of ten tokens in the original Transformer, the dimensions throughout the computation would be:

| Representation | Dimensions |
|---|---|
| Input | 10 × 512 |
| Query per head | 10 × 64 |
| Key per head | 10 × 64 |
| Value per head | 10 × 64 |
| Attention matrix per head | 10 × 10 |
| Output per head | 10 × 64 |
| Concatenated output | 10 × 512 |
| Output projection weights | 512 × 512 |
| Final output | 10 × 512 |

## Does Increasing the Number of Heads Increase Parameters?

Not necessarily. This is something that can be slightly confusing when first looking at multi-head attention.

Suppose we keep the model dimension fixed at 512.

| Number of heads | Dimension per head | Combined dimension |
|---:|---:|---:|
| 1 | 512 | 512 |
| 2 | 256 | 512 |
| 4 | 128 | 512 |
| 8 | 64 | 512 |
| 16 | 32 | 512 |

The total number of query projection weights across all heads is:

{{< katex displayMode=true >}}
\begin{aligned}
P_Q
&=H\times d_{\text{model}}\times d_k \\[8pt]
&=H\times d_{\text{model}}\times
\frac{d_{\text{model}}}{H} \\[8pt]
&=d_{\text{model}}^2
\end{aligned}
{{< /katex >}}

The number of heads cancels out.

As long as the model dimension remains fixed and the head dimension is adjusted accordingly, increasing the number of heads does not increase the number of projection parameters.

It does, however, change how the representation is divided among the heads, the number of attention matrices produced and potentially the computational efficiency of the implementation.

More heads are therefore not automatically better.

## Implementing Multi-Head Attention

PyTorch already provides an implementation of multi-head attention.

```python
import torch
from torch import nn

attention = nn.MultiheadAttention(
    embed_dim=512,
    num_heads=8,
    batch_first=True
)

# Batch size = 2
# Sequence length = 10
# Embedding dimension = 512

X = torch.randn(2, 10, 512)

output, weights = attention(
    X, X, X,
    average_attn_weights=False
)

print(output.shape)
print(weights.shape)
```

Output:

```text
torch.Size([2, 10, 512])
torch.Size([2, 8, 10, 10])
```

The output retains the same shape as the input.

The attention weights contain a separate 10 × 10 attention matrix for each of the eight heads, for every sequence in the batch.

We pass `X` as the query, key and value inputs because we are performing self-attention. The module itself handles the learned projections.

## Position-Wise Feed-Forward Network

Multi-head attention is responsible for allowing tokens to exchange information.

However, attention alone is not the entirety of a Transformer encoder layer. The output of the attention mechanism is also passed through a feed-forward neural network.

The feed-forward network consists of two linear transformations with a nonlinear activation between them.

{{< katex displayMode=true >}}
\operatorname{FFN}(x)
=
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
{{< /katex >}}

In the original Transformer, the first linear layer expands the representation from 512 to 2048 dimensions.

The second linear layer projects it back to 512 dimensions.

{{< katex displayMode=true >}}
512\longrightarrow2048\longrightarrow512
{{< /katex >}}

The corresponding weight and bias dimensions are:

{{< katex displayMode=true >}}
\begin{aligned}
W_1 &\in\mathbb{R}^{512\times2048} \\[8pt]
b_1 &\in\mathbb{R}^{2048} \\[8pt]
W_2 &\in\mathbb{R}^{2048\times512} \\[8pt]
b_2 &\in\mathbb{R}^{512}
\end{aligned}
{{< /katex >}}

The intermediate dimension is commonly denoted by \(d_{\text{ff}}\).

For the original Transformer:

{{< katex displayMode=true >}}
\begin{aligned}
d_{\text{model}} &=512 \\[8pt]
d_{\text{ff}} &=2048=4d_{\text{model}}
\end{aligned}
{{< /katex >}}

This intermediate dimension is a design choice. For example, a network could instead expand the representation to 1024 or some other dimension before projecting it back.

## Why Is It Called Position-Wise?

The same feed-forward network is applied independently to every token in the sequence.

Suppose the output from the attention mechanism is:

{{< katex displayMode=true >}}
Z=
\begin{bmatrix}
z_1^\top\\
z_2^\top\\
\vdots\\
z_T^\top
\end{bmatrix}
{{< /katex >}}

Applying the feed-forward network gives:

{{< katex displayMode=true >}}
\operatorname{FFN}(Z)=
\begin{bmatrix}
\operatorname{FFN}(z_1^\top)\\
\operatorname{FFN}(z_2^\top)\\
\vdots\\
\operatorname{FFN}(z_T^\top)
\end{bmatrix}
{{< /katex >}}

The weights are shared across token positions within a layer. They are not shared between different Transformer layers in the original architecture.

Unlike attention, the feed-forward network does not directly mix information between tokens. Instead, it applies a nonlinear transformation to the features of each contextualized token.

| | Multi-Head Attention | Feed-Forward Network |
|---|---|---|
| Mixes information across tokens | Yes | No |
| Transforms token features | Yes | Yes |
| Uses nonlinear activation | Softmax | ReLU in the original Transformer |
| Parallelizable across positions | Yes | Yes |
| Output dimension | Model dimension | Model dimension |

## Residual Connections and Layer Normalization

There are two other components of the Transformer architecture that are worth discussing before looking at the complete encoder.

### Residual Connections

Instead of directly replacing an input representation with the output of a sublayer, we add the original representation back to it.

{{< katex displayMode=true >}}
y=x+F(x)
{{< /katex >}}

Here, \(F(x)\) could represent either the attention mechanism or the feed-forward network.

Residual connections provide a more direct path for information and gradients to flow through the network.

This is also why the attention output and the feed-forward output are projected back to the model dimension. Both sides of the residual addition must have compatible shapes.

### Layer Normalization

Layer normalization normalizes the features within each token representation.

For a vector of dimension \(d\):

{{< katex displayMode=true >}}
\begin{aligned}
\mu&=\frac{1}{d}\sum_{i=1}^{d}x_i \\[10pt]
\sigma^2&=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
\end{aligned}
{{< /katex >}}

The normalized representation is then obtained as:

{{< katex displayMode=true >}}
\operatorname{LayerNorm}(x)=
\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\beta
{{< /katex >}}

Where:

- The mean and variance are calculated across the features of a token.
- Gamma is a learned scaling vector.
- Beta is a learned shifting vector.
- Epsilon prevents division by zero.

Unlike batch normalization, layer normalization does not depend on statistics computed across different examples in a batch.

## A Complete Encoder Layer

In the original Transformer, a residual connection and layer normalization are applied after each sublayer.

Ignoring dropout for simplicity, one encoder layer can be written as:

{{< katex displayMode=true >}}
\begin{aligned}
H_1&=\operatorname{LayerNorm}
\left(X+\operatorname{MHA}(X)\right)
\\[12pt]
H_2&=\operatorname{LayerNorm}
\left(H_1+\operatorname{FFN}(H_1)\right)
\end{aligned}
{{< /katex >}}

This arrangement is known as post-normalization, since normalization is applied after the sublayer and the residual addition.

Many modern Transformer architectures use pre-normalization instead.

{{< katex displayMode=true >}}
\begin{aligned}
H_1&=X+\operatorname{MHA}
\left(\operatorname{LayerNorm}(X)\right)
\\[12pt]
H_2&=H_1+\operatorname{FFN}
\left(\operatorname{LayerNorm}(H_1)\right)
\end{aligned}
{{< /katex >}}

The difference lies in where normalization occurs.

## Positional Encoding

Since the encoder processes all input positions in parallel, it needs some way of distinguishing the order of the tokens.

The original Transformer adds positional encodings to the token embeddings before passing them to the encoder.

{{< katex displayMode=true >}}
X=E+P
{{< /katex >}}

Here, \(E\) represents the token embeddings and \(P\) represents the positional encodings.

The original paper uses sinusoidal functions to generate these encodings.

{{< katex displayMode=true >}}
\begin{aligned}
PE_{(pos,2i)}
&=
\sin\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
\\[12pt]
PE_{(pos,2i+1)}
&=
\cos\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
\end{aligned}
{{< /katex >}}

Different dimensions oscillate at different frequencies, producing distinct representations for different positions.

These positional encodings are deterministic and therefore do not introduce additional trainable parameters.

Other architectures may use learned positional embeddings, relative position representations or rotary positional embeddings (RoPE).

## Stacking Encoder Layers

The original Transformer consists of six encoder layers.

Each layer receives the contextualized representations produced by the previous layer.

{{< katex displayMode=true >}}
\begin{aligned}
H^{(0)} &= X \\[8pt]
H^{(1)} &= \operatorname{Encoder}_1(H^{(0)}) \\[8pt]
H^{(2)} &= \operatorname{Encoder}_2(H^{(1)}) \\[8pt]
&\;\vdots \\[8pt]
H^{(6)} &= \operatorname{Encoder}_6(H^{(5)})
\end{aligned}
{{< /katex >}}

The shape remains unchanged throughout the encoder stack.

{{< katex displayMode=true >}}
H^{(l)}\in\mathbb{R}^{T\times d_{\text{model}}}
{{< /katex >}}

Although tokens can be processed in parallel within an encoder layer, the layers themselves are sequential. The second encoder layer cannot begin its computation on the complete sequence until the first has produced its output.

This distinction between parallelism across token positions and sequential computation across network depth is important.

## A Note on the Decoder

The decoder follows a similar structure but contains an additional attention mechanism.

An original Transformer decoder layer contains:

1. Masked self-attention
2. Encoder-decoder cross-attention
3. A position-wise feed-forward network

### Masked Self-Attention

When generating the next token, the decoder should not have access to tokens that come after the current position.

For example, while predicting the third token in a sentence, the model should not be able to look at the fourth or fifth token.

This is achieved by adding a causal mask to the attention scores before applying softmax.

{{< katex displayMode=true >}}
A=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)
{{< /katex >}}

For a sequence of four tokens, the mask is:

{{< katex displayMode=true >}}
M=
\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix}
{{< /katex >}}

The masked positions receive zero attention weight because:

{{< katex displayMode=true >}}
e^{-\infty}=0
{{< /katex >}}

The decoder can therefore attend to the current position and previous positions, but not future positions.

### Cross-Attention

In cross-attention, the queries are derived from the decoder representations, while the keys and values come from the encoder outputs.

{{< katex displayMode=true >}}
\begin{aligned}
Q&=H_{\text{decoder}}W_Q \\[8pt]
K&=H_{\text{encoder}}W_K \\[8pt]
V&=H_{\text{encoder}}W_V
\end{aligned}
{{< /katex >}}

This allows the decoder to retrieve relevant information from the input sequence while generating the output.

## Transformer Architecture Variants

Not every language model uses the complete encoder-decoder architecture.

| Architecture | Attention mechanism | Examples |
|---|---|---|
| Encoder-only | Bidirectional self-attention | BERT, RoBERTa |
| Decoder-only | Causal self-attention | GPT, Llama |
| Encoder-decoder | Self-attention and cross-attention | T5, BART |

Encoder-only models are commonly used for tasks that require representations of an input sequence.

Decoder-only models are primarily designed for autoregressive generation.

Encoder-decoder models are useful when one sequence needs to be transformed into another, such as in translation or summarization.

The underlying attention mechanism remains largely the same. What changes is how the attention layers are arranged and which tokens they are permitted to attend to.
