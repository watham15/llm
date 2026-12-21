---
title: "L3 — Self-Attention"
weight: 30
---

# Self-Attention

In the previous lecture, we looked at why a token needs a contextual representation rather than just a static embedding. We also introduced the idea of deriving separate query, key and value vectors from each token.

We will now go through the actual computation involved in a self-attention layer.

## Input Representation

Suppose we have a sequence of \(T\) tokens, each represented by an embedding of dimension \(d_{\text{model}}\).

We can arrange these embeddings into a matrix \(X\), where each row represents a token.

{{< katex displayMode=true >}}
X =
\begin{bmatrix}
x_1^\top \\
x_2^\top \\
\vdots \\
x_T^\top
\end{bmatrix}
\in\mathbb{R}^{T\times d_{\text{model}}}
{{< /katex >}}

For example, if we have four tokens and each token has an embedding dimension of 512:

{{< katex displayMode=true >}}
X\in\mathbb{R}^{4\times512}
{{< /katex >}}

The sequence length determines the number of rows, while the embedding dimension determines the number of columns.

Throughout this section, we use the convention of storing tokens as rows. If the tokens are stored as columns instead, some of the matrix multiplications will appear transposed, but the underlying computation remains the same.

## Query, Key and Value Projections

We introduce three trainable weight matrices.

{{< katex displayMode=true >}}
\begin{aligned}
W_Q &\in \mathbb{R}^{d_{\text{model}}\times d_k} \\[8pt]
W_K &\in \mathbb{R}^{d_{\text{model}}\times d_k} \\[8pt]
W_V &\in \mathbb{R}^{d_{\text{model}}\times d_v}
\end{aligned}
{{< /katex >}}

Here, \(d_k\) is the dimensionality of the query and key vectors, while \(d_v\) is the dimensionality of the value vectors.

The query, key and value matrices are obtained by applying linear transformations to the input.

{{< katex displayMode=true >}}
\begin{aligned}
Q &= XW_Q \\[8pt]
K &= XW_K \\[8pt]
V &= XW_V
\end{aligned}
{{< /katex >}}

The resulting dimensions are:

{{< katex displayMode=true >}}
\begin{aligned}
Q &\in\mathbb{R}^{T\times d_k} \\[8pt]
K &\in\mathbb{R}^{T\times d_k} \\[8pt]
V &\in\mathbb{R}^{T\times d_v}
\end{aligned}
{{< /katex >}}

All tokens are projected using the same three weight matrices.

This is important because the model does not learn a separate set of projection weights for every token position. It learns transformations that can be applied to tokens at any position.

For simplicity, we omit projection biases in the following calculations.

### Dimensions of the Projections

Suppose we have:

| Quantity | Value |
|---|---:|
| Sequence length | 10 |
| Model dimension | 512 |
| Query dimension | 64 |
| Key dimension | 64 |
| Value dimension | 64 |

The query projection becomes:

{{< katex displayMode=true >}}
\underbrace{X}_{10\times512}
\underbrace{W_Q}_{512\times64}
=
\underbrace{Q}_{10\times64}
{{< /katex >}}

Similarly:

{{< katex displayMode=true >}}
\begin{aligned}
K &\in\mathbb{R}^{10\times64} \\[8pt]
V &\in\mathbb{R}^{10\times64}
\end{aligned}
{{< /katex >}}

We still have ten tokens. Only the dimensionality of their representations has changed.

## Computing Attention Scores

Once the query and key vectors have been obtained, we need to determine how relevant each token is to every other token.

We do this by taking the dot product between the query of one token and the key of another.

{{< katex displayMode=true >}}
e_{ij} = q_i^\top k_j
{{< /katex >}}

For two vectors of dimension \(d_k\):

{{< katex displayMode=true >}}
q_i^\top k_j =
\sum_{r=1}^{d_k}q_{ir}k_{jr}
{{< /katex >}}

A larger dot product results in a larger unnormalized attention score.

Instead of computing each dot product individually, we can perform all these operations through a single matrix multiplication.

{{< katex displayMode=true >}}
S = QK^\top
{{< /katex >}}

Looking at the dimensions:

{{< katex displayMode=true >}}
\underbrace{Q}_{T\times d_k}
\underbrace{K^\top}_{d_k\times T}
=
\underbrace{S}_{T\times T}
{{< /katex >}}

Written in expanded form:

{{< katex displayMode=true >}}
S =
\begin{bmatrix}
q_1^\top k_1 & q_1^\top k_2 & \cdots & q_1^\top k_T \\
q_2^\top k_1 & q_2^\top k_2 & \cdots & q_2^\top k_T \\
\vdots & \vdots & \ddots & \vdots \\
q_T^\top k_1 & q_T^\top k_2 & \cdots & q_T^\top k_T
\end{bmatrix}
{{< /katex >}}

An element at position \((i,j)\) describes the compatibility between the query of token \(i\) and the key of token \(j\).

At this point, these are merely scores. They can be negative, positive or zero and do not necessarily sum to one.

## Why Do We Scale the Dot Products?

The Transformer does not directly apply softmax to the dot products. It first divides them by the square root of the key dimension.

{{< katex displayMode=true >}}
S_{\text{scaled}} =
\frac{QK^\top}{\sqrt{d_k}}
{{< /katex >}}

To understand why, consider what happens as the dimensionality of the query and key vectors increases.

A dot product is a sum of individual component-wise products.

{{< katex displayMode=true >}}
q^\top k =
q_1k_1+q_2k_2+\cdots+q_{d_k}k_{d_k}
{{< /katex >}}

Under the simplifying assumption that the components are independent, have zero mean and unit variance:

{{< katex displayMode=true >}}
\begin{aligned}
\mathbb{E}[q^\top k] &= 0 \\[8pt]
\operatorname{Var}(q^\top k) &= d_k \\[8pt]
\operatorname{Std}(q^\top k) &= \sqrt{d_k}
\end{aligned}
{{< /katex >}}

As the dimensionality increases, the dot products tend to have a larger spread.

Dividing by the standard deviation gives us:

{{< katex displayMode=true >}}
\operatorname{Var}
\left(
\frac{q^\top k}{\sqrt{d_k}}
\right)
=1
{{< /katex >}}

This helps keep the magnitude of the scores under control.

### Effect on Softmax

Consider two sets of scores:

{{< katex displayMode=true >}}
\begin{aligned}
s_1 &= [1,2,3] \\[8pt]
s_2 &= [10,20,30]
\end{aligned}
{{< /katex >}}

Applying softmax:

{{< katex displayMode=true >}}
\begin{aligned}
\operatorname{softmax}(s_1)
&\approx [0.090,0.245,0.665] \\[8pt]
\operatorname{softmax}(s_2)
&\approx [0.000000002,0.000045,0.999955]
\end{aligned}
{{< /katex >}}

Both sets have the same ordering of scores, but the second produces a distribution that is almost entirely concentrated on one element.

This is referred to as softmax saturation. When the outputs become very close to zero or one, the gradients can become extremely small.

Scaling the scores reduces the likelihood of this happening, particularly when the query and key dimensions are large.

For \(d_k=64\), the scaling factor is simply:

{{< katex displayMode=true >}}
\sqrt{64}=8
{{< /katex >}}

It is the query/key dimension that determines the scaling factor, not the sequence length or the model embedding dimension.

## Obtaining Attention Weights

We apply softmax independently to each row of the scaled score matrix.

{{< katex displayMode=true >}}
A =
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)
{{< /katex >}}

For an individual element:

{{< katex displayMode=true >}}
\alpha_{ij} =
\frac{
\exp\left(\frac{q_i^\top k_j}{\sqrt{d_k}}\right)
}{
\displaystyle\sum_{r=1}^{T}
\exp\left(\frac{q_i^\top k_r}{\sqrt{d_k}}\right)
}
{{< /katex >}}

After applying softmax, each row represents a probability distribution over the tokens in the sequence.

{{< katex displayMode=true >}}
\begin{aligned}
0 &\leq \alpha_{ij}\leq 1 \\[8pt]
\sum_{j=1}^{T}\alpha_{ij} &= 1
\end{aligned}
{{< /katex >}}

We normalize row-wise because, for each query, we want to determine how much information should be collected from each of the available value vectors.

The columns of the attention matrix do not necessarily sum to one.

## Combining the Value Vectors

So far, we have only calculated how much attention each token should pay to every other token.

The actual information being transferred comes from the value vectors.

For the token at position \(i\):

{{< katex displayMode=true >}}
z_i = \sum_{j=1}^{T}\alpha_{ij}v_j
{{< /katex >}}

For the entire sequence, this becomes another matrix multiplication.

{{< katex displayMode=true >}}
Z=AV
{{< /katex >}}

The dimensions are:

{{< katex displayMode=true >}}
\underbrace{A}_{T\times T}
\underbrace{V}_{T\times d_v}
=
\underbrace{Z}_{T\times d_v}
{{< /katex >}}

Each output token now contains a combination of information from the input sequence.

The number of output tokens remains unchanged, but their representations have become contextualized.

## Scaled Dot-Product Attention

Putting the previous operations together gives us the standard attention equation used in Transformers.

{{< katex displayMode=true >}}
\boxed{
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
}
{{< /katex >}}

There are three main operations inside this equation:

- Compute the compatibility between queries and keys.
- Scale and normalize the scores.
- Use the normalized scores to combine the values.

| Operation | Output dimension |
|---|---|
| Query projection | \(T\times d_k\) |
| Key projection | \(T\times d_k\) |
| Value projection | \(T\times d_v\) |
| Query-key dot product | \(T\times T\) |
| Scaling | \(T\times T\) |
| Softmax | \(T\times T\) |
| Weighted sum of values | \(T\times d_v\) |

## Numerical Example

Let us consider a sequence of three tokens, with query, key and value vectors of dimension two.

Assume that the following matrices have already been obtained through the projection operations.

{{< katex displayMode=true >}}
Q=
\begin{bmatrix}
1&0\\
0&1\\
1&1
\end{bmatrix}
\qquad
K=
\begin{bmatrix}
1&0\\
0&1\\
1&1
\end{bmatrix}
\qquad
V=
\begin{bmatrix}
2&0\\
0&2\\
1&1
\end{bmatrix}
{{< /katex >}}

### Step 1: Calculate the Attention Scores

We compute the dot product between each query and each key.

{{< katex displayMode=true >}}
K^\top =
\begin{bmatrix}
1&0&1\\
0&1&1
\end{bmatrix}
{{< /katex >}}

Therefore:

{{< katex displayMode=true >}}
\begin{aligned}
S &= QK^\top \\[8pt]
&=
\begin{bmatrix}
1&0\\
0&1\\
1&1
\end{bmatrix}
\begin{bmatrix}
1&0&1\\
0&1&1
\end{bmatrix}
\\[12pt]
&=
\begin{bmatrix}
1&0&1\\
0&1&1\\
1&1&2
\end{bmatrix}
\end{aligned}
{{< /katex >}}

The resulting matrix has dimensions \(3\times3\), since there are three queries and three keys.

### Step 2: Scale the Scores

Since the key dimension is two:

{{< katex displayMode=true >}}
\begin{aligned}
d_k &= 2 \\[8pt]
\sqrt{d_k} &= \sqrt{2}\approx1.4142
\end{aligned}
{{< /katex >}}

Dividing every element by this value:

{{< katex displayMode=true >}}
S_{\text{scaled}}
\approx
\begin{bmatrix}
0.7071&0&0.7071\\
0&0.7071&0.7071\\
0.7071&0.7071&1.4142
\end{bmatrix}
{{< /katex >}}

### Step 3: Apply Row-Wise Softmax

Taking the first row as an example:

{{< katex displayMode=true >}}
\begin{aligned}
\alpha_{11}
&=
\frac{e^{0.7071}}
{e^{0.7071}+e^0+e^{0.7071}}
\approx0.4011 \\[12pt]
\alpha_{12}
&=
\frac{e^0}
{e^{0.7071}+e^0+e^{0.7071}}
\approx0.1978 \\[12pt]
\alpha_{13}
&\approx0.4011
\end{aligned}
{{< /katex >}}

Repeating this for every row gives us:

{{< katex displayMode=true >}}
A\approx
\begin{bmatrix}
0.4011&0.1978&0.4011\\
0.1978&0.4011&0.4011\\
0.2483&0.2483&0.5035
\end{bmatrix}
{{< /katex >}}

Notice how each row sums to approximately one, allowing for rounding errors.

### Step 4: Multiply by the Value Matrix

{{< katex displayMode=true >}}
Z=
\begin{bmatrix}
0.4011&0.1978&0.4011\\
0.1978&0.4011&0.4011\\
0.2483&0.2483&0.5035
\end{bmatrix}
\begin{bmatrix}
2&0\\
0&2\\
1&1
\end{bmatrix}
{{< /katex >}}

For the first output token:

{{< katex displayMode=true >}}
\begin{aligned}
z_1 &=
0.4011
\begin{bmatrix}2\\0\end{bmatrix}
+
0.1978
\begin{bmatrix}0\\2\end{bmatrix}
+
0.4011
\begin{bmatrix}1\\1\end{bmatrix}
\\[12pt]
&\approx
\begin{bmatrix}
1.2033\\
0.7967
\end{bmatrix}
\end{aligned}
{{< /katex >}}

The final output, calculated using the unrounded attention weights, is approximately:

{{< katex displayMode=true >}}
Z\approx
\begin{bmatrix}
1.2033&0.7967\\
0.7967&1.2033\\
1.0000&1.0000
\end{bmatrix}
{{< /katex >}}

Compare the original value matrix with the output matrix. Each output vector is no longer just an isolated representation of its corresponding token. It has collected information from the other tokens as well.

## Implementing Self-Attention

The actual computation can be implemented in PyTorch using a few matrix operations.

```python
import torch
import math


def attention(Q, K, V):
    d_k = Q.shape[-1]

    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(d_k)

    weights = torch.softmax(scores, dim=-1)

    output = weights @ V

    return output, weights
```

Using the matrices from the previous example:

```python
Q = torch.tensor([
    [1., 0.],
    [0., 1.],
    [1., 1.]
])

K = Q.clone()

V = torch.tensor([
    [2., 0.],
    [0., 2.],
    [1., 1.]
])

output, weights = attention(Q, K, V)

print(weights)
print(output)
```

The function returns both the contextualized representations and the attention weights used to construct them.

In practice, the matrices \(Q\), \(K\) and \(V\) would be obtained from trainable linear layers rather than being defined manually.

## Trainable Parameters

It is easy to confuse the attention weights with the trainable weight matrices.

The trainable parameters are:

{{< katex displayMode=true >}}
W_Q,\quad W_K,\quad W_V
{{< /katex >}}

The attention matrix \(A\), on the other hand, is computed dynamically for each input.

Consider two different input sentences. Both pass through the same projection matrices, but they produce different queries, keys, values and consequently different attention weights.

The number of trainable projection weights in a single attention head, excluding biases, is:

{{< katex displayMode=true >}}
\begin{aligned}
P_Q &= d_{\text{model}}d_k \\[8pt]
P_K &= d_{\text{model}}d_k \\[8pt]
P_V &= d_{\text{model}}d_v
\end{aligned}
{{< /katex >}}

Adding them together:

{{< katex displayMode=true >}}
P_{\text{QKV}}
=
d_{\text{model}}(2d_k+d_v)
{{< /katex >}}

If the query, key and value dimensions are equal:

{{< katex displayMode=true >}}
P_{\text{QKV}}=3d_{\text{model}}d_k
{{< /katex >}}

Increasing the sequence length does not increase the number of trainable parameters in these projections. It increases the number of computations and intermediate activations.

## Computational Complexity

For a sequence of length \(T\), computing the query-key dot products requires:

{{< katex displayMode=true >}}
O(T^2d_k)
{{< /katex >}}

Multiplying the attention matrix by the value matrix requires:

{{< katex displayMode=true >}}
O(T^2d_v)
{{< /katex >}}

Assuming equal key and value dimensions, the complexity of these attention operations becomes:

{{< katex displayMode=true >}}
O(T^2d_k)
{{< /katex >}}

The standard attention matrix itself contains:

{{< katex displayMode=true >}}
T^2
{{< /katex >}}

elements.

| Sequence length | Attention matrix elements |
|---:|---:|
| 128 | 16,384 |
| 256 | 65,536 |
| 512 | 262,144 |
| 1,024 | 1,048,576 |
| 2,048 | 4,194,304 |
| 4,096 | 16,777,216 |

This quadratic growth is one of the main reasons why processing long sequences becomes expensive in Transformers.

Memory-efficient implementations can avoid explicitly storing the entire attention matrix, although standard exact full attention still involves pairwise interactions between tokens.

## Self-Attention and Token Position

There is one problem with the self-attention mechanism discussed so far.

None of its operations explicitly accounts for the position of a token in a sentence.

For example:

> The dog chased the cat.

> The cat chased the dog.

Both sentences contain the same words but convey different meanings.

Without positional information, unmasked self-attention is permutation equivariant. Rearranging the input tokens simply rearranges the corresponding output representations.

Mathematically, for a permutation matrix \(P\):

{{< katex displayMode=true >}}
\operatorname{SelfAttention}(PX)
=
P\operatorname{SelfAttention}(X)
{{< /katex >}}

Unlike an RNN, which processes tokens in a particular order, the Transformer encoder needs an explicit way to account for token positions.

This is why positional encodings or other positional mechanisms are introduced into Transformer architectures.

## Limitations of a Single Attention Head

So far, we have considered only one set of query, key and value projection matrices.

A sentence can contain several relationships that are worth capturing simultaneously. A particular token may need information about its grammatical role, its relationship with another noun, or the broader meaning of the sentence.

With a single attention head, all these interactions must be represented through one attention distribution per query.

Instead, we can introduce multiple sets of learned projections, allowing different attention mechanisms to operate on the same sequence in parallel.

This leads us to multi-head attention, which we will look at in the next lecture.
