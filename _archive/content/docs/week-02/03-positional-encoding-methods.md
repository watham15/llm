---
title: "L7 — Positional Encoding Methods and Limitations"
weight: 30
---

# Positional Encoding Methods and Limitations

We have already looked at sinusoidal positional encoding and the mathematics behind it. In this lecture, we take a step back and examine the problem it was designed to solve, along with some alternative ways of representing positions.

There is no requirement that a Transformer must use sine and cosine functions. That was a particular design choice made in the original Transformer architecture.

Understanding why simpler alternatives have certain limitations makes the reasoning behind that choice much clearer.

## Why Does Word Order Matter?

Consider the sentence:

> I am home today.

Now interchange the last two words:

> I am today home.

Both sequences contain the same set of words, but their ordering is different.

This may not appear to be a significant problem in such a short example. However, in longer sentences, changing the positions of words can completely alter their meaning.

The issue with ordinary self-attention is that it has no inherent mechanism for identifying the positions of tokens.

To understand this, let us revisit its computation.

Suppose the sentence contains four tokens with representations:

{{< katex displayMode=true >}}
h_1,h_2,h_3,h_4
{{< /katex >}}

We want to calculate a contextualized representation for the first token.

After obtaining its query vector and the keys and values of all four tokens:

{{< katex displayMode=true >}}
\begin{aligned}
s_{1j}&=\frac{q_1^\top k_j}{\sqrt{d_k}}\\[10pt]
\alpha_{1j}
&=\frac{\exp(s_{1j})}
{\sum_{r=1}^{4}\exp(s_{1r})}
\end{aligned}
{{< /katex >}}

The contextualized representation becomes:

{{< katex displayMode=true >}}
\begin{aligned}
z_1
&=\sum_{j=1}^{4}\alpha_{1j}v_j\\[10pt]
&=\alpha_{11}v_1+\alpha_{12}v_2
+\alpha_{13}v_3+\alpha_{14}v_4
\end{aligned}
{{< /katex >}}

Now interchange the third and fourth tokens.

Their keys and values are interchanged accordingly.

The resulting representation for the first token is:

{{< katex displayMode=true >}}
z'_1=
\alpha_{11}v_1+\alpha_{12}v_2
+\alpha_{14}v_4+\alpha_{13}v_3
{{< /katex >}}

But addition is commutative, so:

{{< katex displayMode=true >}}
z'_1=z_1
{{< /katex >}}

The order in which these contributions appear in the sum does not matter.

Without positional information, the representation of a token depends on what other tokens are present but not on the order in which they appear.

This is the problem we need to address.

## Permutation Equivariance of Self-Attention

The distinction between permutation invariance and permutation equivariance is worth making here.

A permutation-invariant function returns exactly the same output when its inputs are rearranged.

{{< katex displayMode=true >}}
f(PX)=f(X)
{{< /katex >}}

A permutation-equivariant function rearranges its outputs in the same way as its inputs.

{{< katex displayMode=true >}}
f(PX)=Pf(X)
{{< /katex >}}

Ordinary, unmasked self-attention without positional information is permutation equivariant.

To see why, let:

{{< katex displayMode=true >}}
\begin{aligned}
Q&=XW_Q\\[8pt]
K&=XW_K\\[8pt]
V&=XW_V
\end{aligned}
{{< /katex >}}

If we rearrange the input sequence using a permutation matrix R:

{{< katex displayMode=true >}}
X'=RX
{{< /katex >}}

The projected matrices become:

{{< katex displayMode=true >}}
\begin{aligned}
Q'&=RQ\\[8pt]
K'&=RK\\[8pt]
V'&=RV
\end{aligned}
{{< /katex >}}

The new attention scores are:

{{< katex displayMode=true >}}
\begin{aligned}
Q'K'^\top
&=(RQ)(RK)^\top\\[8pt]
&=RQK^\top R^\top
\end{aligned}
{{< /katex >}}

Applying row-wise softmax to this rearranged score matrix produces a correspondingly rearranged attention matrix.

{{< katex displayMode=true >}}
A'=RAR^\top
{{< /katex >}}

The attention output becomes:

{{< katex displayMode=true >}}
\begin{aligned}
Z'&=A'V'\\[8pt]
&=RAR^\top RV\\[8pt]
&=RAV\\[8pt]
&=RZ
\end{aligned}
{{< /katex >}}

We used the property of permutation matrices:

{{< katex displayMode=true >}}
R^\top R=I
{{< /katex >}}

Hence:

{{< katex displayMode=true >}}
\boxed{
\operatorname{SelfAttention}(RX)
=
R\operatorname{SelfAttention}(X)
}
{{< /katex >}}

The underlying representations are simply rearranged.

This property applies to unmasked attention without positional information. Causal masking introduces an ordering constraint and changes the argument.

## What Happens in Machine Translation?

Suppose the encoder processes an English sentence and produces contextualized representations for each of its tokens.

The decoder then attends to these representations using cross-attention.

If the source sentence is rearranged, an encoder without positional information produces a corresponding rearrangement of its output representations.

Let the original encoder outputs produce the key and value matrices K and V.

Rearranging the encoder outputs gives:

{{< katex displayMode=true >}}
\begin{aligned}
K'&=RK\\[8pt]
V'&=RV
\end{aligned}
{{< /katex >}}

The decoder queries remain unchanged.

The new cross-attention weights become:

{{< katex displayMode=true >}}
\begin{aligned}
A'
&=
\operatorname{softmax}
\left(
\frac{QK^\top R^\top}{\sqrt{d_k}}
\right)
\\[12pt]
&=AR^\top
\end{aligned}
{{< /katex >}}

And the cross-attention output is:

{{< katex displayMode=true >}}
\begin{aligned}
Z'&=A'V'\\[8pt]
&=AR^\top RV\\[8pt]
&=AV\\[8pt]
&=Z
\end{aligned}
{{< /katex >}}

Cross-attention is therefore invariant to the corresponding rearrangement of its keys and values.

This explains why merely rearranging the encoder representations would not give the decoder enough information to distinguish the original source sentence from a permutation of that sentence.

We need to break this symmetry by providing the encoder with positional information.

## Where Should Positional Information Be Introduced?

A vocabulary embedding matrix stores a vector for every token in the vocabulary.

For a vocabulary of size V and a model dimension of 512:

{{< katex displayMode=true >}}
E\in\mathbb{R}^{V\times512}
{{< /katex >}}

Whenever a token appears in a sentence, we retrieve its corresponding row from this matrix.

Suppose the token *I* appears at both the first and fifth positions of a sentence.

Both occurrences initially receive the same embedding.

{{< katex displayMode=true >}}
h_{\text{I},0}=h_{\text{I},4}
{{< /katex >}}

We would like their input representations to be distinguishable.

Introduce a position-dependent vector p_j and add it to the token embedding.

{{< katex displayMode=true >}}
x_j=h_j+p_j
{{< /katex >}}

The two occurrences of *I* now become:

{{< katex displayMode=true >}}
\begin{aligned}
x_0&=h_{\text{I}}+p_0\\[8pt]
x_4&=h_{\text{I}}+p_4
\end{aligned}
{{< /katex >}}

The token information is still present, but the resulting vectors also contain information about their respective positions.

Since addition requires compatible shapes:

{{< katex displayMode=true >}}
h_j,p_j,x_j\in\mathbb{R}^{d_{\text{model}}}
{{< /katex >}}

There are several possible choices for the positional vector p_j.

## Method 1: Constant Positional Vectors

Perhaps the simplest approach is to fill every component of the positional vector with the position index.

For a model dimension of four:

{{< katex displayMode=true >}}
\begin{aligned}
p_0&=
\begin{bmatrix}0\\0\\0\\0\end{bmatrix}
\qquad
p_1=
\begin{bmatrix}1\\1\\1\\1\end{bmatrix}
\\[12pt]
p_2&=
\begin{bmatrix}2\\2\\2\\2\end{bmatrix}
\qquad
p_3=
\begin{bmatrix}3\\3\\3\\3\end{bmatrix}
\end{aligned}
{{< /katex >}}

More generally:

{{< katex displayMode=true >}}
p_j=j\mathbf{1}
{{< /katex >}}

Where the vector of ones has the same dimension as the token embedding.

This does provide positional information. It even provides an exact notion of relative distance.

{{< katex displayMode=true >}}
\begin{aligned}
\|p_i-p_j\|_2
&=\|(i-j)\mathbf{1}\|_2\\[8pt]
&=\sqrt{d_{\text{model}}}|i-j|
\end{aligned}
{{< /katex >}}

The main problem is the numerical scale.

Suppose a token embedding is:

{{< katex displayMode=true >}}
h=
\begin{bmatrix}
0.02\\
-0.04\\
0.05\\
0.01
\end{bmatrix}
{{< /katex >}}

If that token occurs at position 256, its positional vector becomes:

{{< katex displayMode=true >}}
p_{256}=
\begin{bmatrix}
256\\
256\\
256\\
256
\end{bmatrix}
{{< /katex >}}

Adding them:

{{< katex displayMode=true >}}
h+p_{256}=
\begin{bmatrix}
256.02\\
255.96\\
256.05\\
256.01
\end{bmatrix}
{{< /katex >}}

The positional component is now overwhelmingly larger than the original embedding values.

The token information has not mathematically disappeared, but the mismatch in scale can make it harder for the network to use effectively.

### Can We Simply Scale Down the Position?

We could multiply the position index by some small constant.

{{< katex displayMode=true >}}
p_j=cj\mathbf{1}
{{< /katex >}}

For example:

{{< katex displayMode=true >}}
c=10^{-3}
{{< /katex >}}

The positional vector at position 256 would then contain 0.256 instead of 256.

This improves the numerical range for that particular sequence length.

However, the magnitude still grows linearly with the position index.

{{< katex displayMode=true >}}
\|p_j\|_2=|c|j\sqrt{d_{\text{model}}}
{{< /katex >}}

As we increase the supported sequence length, we eventually run into the same issue again.

The position vectors also all lie along a single direction in embedding space.

So while this method can encode exact absolute and relative positions, it is a very restricted representation.

### Normalizing by Maximum Sequence Length

Another possibility would be:

{{< katex displayMode=true >}}
p_j=\frac{j}{T_{\max}}\mathbf{1}
{{< /katex >}}

This restricts the values to a reasonable range for positions within the chosen maximum length.

However, a change in the maximum supported length changes the numerical encoding of every position. The representation also remains confined to one direction.

The method solves part of the magnitude problem but still lacks the richer structure that we would like the positional vectors to have.

## Method 2: One-Hot Positional Encoding

We could assign a unique one-hot representation to every possible position.

For four positions:

{{< katex displayMode=true >}}
P=
\begin{bmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}
{{< /katex >}}

Unlike the constant-vector approach, the encoding does not grow in magnitude as the position index increases.

Every position receives a distinct vector, and every vector has a norm of one.

{{< katex displayMode=true >}}
\|p_j\|_2=1
{{< /katex >}}

However, the one-hot representation has a couple of limitations.

### Dimensionality

For a maximum sequence length of 1024, a direct one-hot positional representation would require 1024 dimensions.

If the token embedding dimension is 512, we cannot directly add these two vectors.

{{< katex displayMode=true >}}
h_j\in\mathbb{R}^{512},
\qquad
p_j\in\mathbb{R}^{1024}
{{< /katex >}}

We would need an additional projection to bring the positional representations into the model dimension.

### Sparsity

Every one-hot vector contains exactly one nonzero value.

For a maximum sequence length of 1024, each vector contains 1023 zeros.

While these vectors can be represented efficiently using integer indices, directly using them as dense vectors is unnecessarily sparse.

### Lack of Relative Distance

Consider positions 0, 1 and 3.

{{< katex displayMode=true >}}
p_0=
\begin{bmatrix}1\\0\\0\\0\end{bmatrix}
\qquad
p_1=
\begin{bmatrix}0\\1\\0\\0\end{bmatrix}
\qquad
p_3=
\begin{bmatrix}0\\0\\0\\1\end{bmatrix}
{{< /katex >}}

Their Euclidean distances are:

{{< katex displayMode=true >}}
\begin{aligned}
\|p_0-p_1\|_2&=\sqrt{2}\\[8pt]
\|p_0-p_3\|_2&=\sqrt{2}
\end{aligned}
{{< /katex >}}

Despite position 1 being closer to position 0 than position 3, the positional representations do not reflect that relationship.

In fact, any two distinct one-hot vectors are orthogonal.

{{< katex displayMode=true >}}
p_i^\top p_j=
\begin{cases}
1,&i=j\\
0,&i\neq j
\end{cases}
{{< /katex >}}

The representations distinguish absolute positions perfectly but do not intrinsically encode relative proximity.

This does not mean a model could never learn relationships from one-hot positions. It simply means that those relationships are not built into the initial representation.

## Method 3: Learned Positional Embeddings

Instead of manually constructing a positional representation, we could allow the network to learn one.

This is similar to how we learn token embeddings.

We maintain a trainable positional embedding table:

{{< katex displayMode=true >}}
P\in\mathbb{R}^{T_{\max}\times d_{\text{model}}}
{{< /katex >}}

Each row represents one possible position.

For a maximum sequence length of 256 and a model dimension of 512:

{{< katex displayMode=true >}}
P\in\mathbb{R}^{256\times512}
{{< /katex >}}

Initially, its values are typically initialized randomly, following the model's chosen parameter initialization scheme.

During training, gradients update these vectors along with the other model parameters.

For position j, an illustrative gradient descent update would be:

{{< katex displayMode=true >}}
p_j\leftarrow
p_j-\eta\frac{\partial\mathcal L}{\partial p_j}
{{< /katex >}}

Where:

- Eta is the learning rate.
- L is the training loss.
- The gradient determines how the positional representation should change.

In practice, language models often use optimizers such as Adam or AdamW rather than plain gradient descent.

### Connection to One-Hot Encoding

A learned embedding lookup can also be understood as multiplying a one-hot position vector by a trainable matrix.

Let the one-hot vector corresponding to position j be:

{{< katex displayMode=true >}}
o_j\in\mathbb{R}^{1\times T_{\max}}
{{< /katex >}}

Let the positional embedding matrix be:

{{< katex displayMode=true >}}
P\in\mathbb{R}^{T_{\max}\times d_{\text{model}}}
{{< /katex >}}

Then:

{{< katex displayMode=true >}}
p_j=o_jP
{{< /katex >}}

This operation simply selects the j-th row of P.

In an actual implementation, there is no need to explicitly construct the one-hot vector. We can use an integer index to retrieve the appropriate row directly.

### Parameter Count

The positional embedding table introduces:

{{< katex displayMode=true >}}
P_{\text{trainable}}
=T_{\max}d_{\text{model}}
{{< /katex >}}

For 256 positions and 512 embedding dimensions:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{trainable}}
&=256\times512\\[8pt]
&=131,072
\end{aligned}
{{< /katex >}}

For 1024 positions:

{{< katex displayMode=true >}}
1024\times512=524,288
{{< /katex >}}

The number of trainable parameters increases linearly with the maximum number of supported positions.

## Limitations of Learned Positional Embeddings

Learned positional embeddings are perfectly legitimate and are used by several successful Transformer architectures. The limitations discussed in the lecture mainly concern randomly initialized absolute positional embeddings and their ability to generalize.

### Unequal Training Across Positions

Suppose we allocate positional embeddings for 512 tokens, but every sentence in the training dataset has a length of at most 40 tokens.

With zero-based indexing, the positions that receive meaningful training are:

{{< katex displayMode=true >}}
j\in\{0,1,\ldots,39\}
{{< /katex >}}

The positional representations corresponding to positions 40 through 511 do not appear in real input tokens during training.

Consequently, they do not receive useful task-driven gradients.

Ignoring possible optimizer-side effects such as weight decay:

{{< katex displayMode=true >}}
\frac{\partial\mathcal L}{\partial p_j}=0,
\qquad j\geq40
{{< /katex >}}

Now suppose we receive a sentence containing 44 tokens during inference.

Its last four positions use embeddings that the model has never meaningfully trained.

The table technically contains entries for those positions, but that does not mean their representations are useful.

Even among the positions seen during training, later positions may occur less frequently than earlier positions.

For example:

| Position | Illustrative number of training occurrences |
|---:|---:|
| 0 | 10,000 |
| 10 | 8,000 |
| 20 | 4,000 |
| 30 | 500 |
| 39 | 20 |
| 40 and beyond | 0 |

These values are hypothetical, but they illustrate how positional representations can receive different amounts of training depending on the sequence length distribution.

### No Guaranteed Initial Distance Structure

Since the vectors are initialized randomly, there is no guarantee that neighbouring positions will have similar positional representations.

For example, it is entirely possible for:

{{< katex displayMode=true >}}
\|p_{20}-p_{21}\|_2
>
\|p_{20}-p_{100}\|_2
{{< /katex >}}

The representations of adjacent positions may initially be farther apart than those of distant positions.

The model has to learn any useful positional structure from the training objective.

This is an additional burden compared with a fixed representation in which some of that structure is already present.

### Fixed Maximum Position Table

If the learned table contains 512 rows, a position beyond index 511 does not have a corresponding embedding.

We would need to extend, interpolate or otherwise modify the table to accommodate longer sequences.

Doing so does not automatically guarantee good performance at those new positions.

## Method 4: Sinusoidal Positional Encoding

The original Transformer uses a deterministic encoding instead of learning an independent vector for each position.

{{< katex displayMode=true >}}
\begin{aligned}
PE(j,2i)
&=
\sin\left(
\frac{j}{10000^{2i/d_{\text{model}}}}
\right)
\\[12pt]
PE(j,2i+1)
&=
\cos\left(
\frac{j}{10000^{2i/d_{\text{model}}}}
\right)
\end{aligned}
{{< /katex >}}

We discussed its calculation in Lecture 5, so we will focus on how it addresses the limitations of the previous methods.

### Bounded Numerical Values

Unlike constant positional vectors:

{{< katex displayMode=true >}}
-1\leq PE(j,r)\leq1
{{< /katex >}}

The encoding does not grow indefinitely with the position index.

This avoids the specific problem of increasingly large positional values overwhelming the token embeddings.

### Fixed Representation Dimension

The dimensionality of the positional vectors is determined by the model dimension rather than the maximum sequence length.

{{< katex displayMode=true >}}
p_j\in\mathbb{R}^{d_{\text{model}}}
{{< /katex >}}

Whether the sequence contains 10 or 1000 tokens, each positional vector still has the same number of dimensions.

### Relative Distance Structure

As derived in Lecture 5:

{{< katex displayMode=true >}}
\|p_a-p_b\|_2^2
=
2\sum_{i=0}^{d_{\text{model}}/2-1}
[1-\cos((a-b)\omega_i)]
{{< /katex >}}

Consequently, the distance between two positional vectors depends on their relative separation.

The representation of position 10 relative to position 14 follows the same distance relationship as position 100 relative to position 104.

This structure is built into the encoding instead of needing to be learned entirely from scratch.

### Positions Beyond the Training Sequence Length

A sinusoidal encoding can be calculated directly for any position index.

For example, even if the largest training position was 39, we can evaluate:

{{< katex displayMode=true >}}
p_{40},p_{41},p_{42},p_{43}
{{< /katex >}}

using the same mathematical formula.

This gives fixed sinusoidal encodings an advantage over a learned lookup table when dealing with previously unseen positions.

However, it is important to distinguish mathematical extrapolation from model generalization.

The encoding can be generated for a larger position, but the model may not necessarily have learned how to use it effectively.

## Comparing Positional Encoding Methods

| Property | Constant vector | One-hot | Learned absolute | Sinusoidal |
|---|---|---|---|---|
| Distinguishes positions | Yes | Yes | Yes | Yes |
| Bounded values by construction | No | Yes | No | Yes |
| Fixed model dimension | Yes | Not directly | Yes | Yes |
| Built-in relative distance structure | Yes | No | Not guaranteed | Yes |
| Trainable parameters | 0 | 0 before projection | T_max × d_model | 0 |
| Can generate unseen positions | Yes | Requires extending representation | Not directly | Yes |
| Uses multiple feature directions | No | Yes | Yes | Yes |

The constant-vector method has meaningful relative distances, but a restricted representation and potentially problematic magnitude.

One-hot encoding has unique and bounded representations, but all distinct positions are equally distant.

Learned positional embeddings are flexible and can adapt to the training objective, but their effectiveness depends on which positions the model encounters.

Sinusoidal encodings introduce a useful positional structure without requiring additional trainable parameters.

None of these observations establish that sinusoidal encodings are universally superior. Learned positional representations and several newer positional mechanisms can perform extremely well in practice.

## Absolute and Relative Positional Information

The positional encoding methods discussed so far are primarily absolute positional representations.

An absolute positional encoding tells the model something about the position of an individual token.

{{< katex displayMode=true >}}
p_j=f(j)
{{< /katex >}}

For example, position 5 receives a particular encoding regardless of the other words in the sentence.

A relative positional mechanism instead focuses on the separation between two tokens.

{{< katex displayMode=true >}}
r_{ij}=f(i-j)
{{< /katex >}}

Consider two instances of adjacent words:

| Token positions | Relative displacement |
|---|---:|
| 2 and 3 | 1 |
| 10 and 11 | 1 |
| 100 and 101 | 1 |

Although their absolute positions differ, their relative positions are identical.

This is often useful in language because many relationships do not depend on where in the sentence they occur.

An adjective appearing immediately before a noun maintains a similar relationship whether it occurs at the beginning or towards the end of a sentence.

Sinusoidal positional encoding assigns absolute positional vectors, but its mathematical structure also allows relative positional relationships to be expressed.

## Beyond the Original Transformer

*Additional context. The lecture introduces these ideas but leaves their detailed treatment for later in the course.*

Positional encoding has changed considerably since the original Transformer was introduced.

Many architectures represent positional information within the attention mechanism itself rather than simply adding a vector to each input embedding.

### Learned Absolute Positional Embeddings

Used in architectures such as BERT and GPT-2.

A trainable positional vector is retrieved for each token position and added to its token embedding.

{{< katex displayMode=true >}}
x_j=h_j+p_j
{{< /katex >}}

### Relative Positional Bias

Instead of modifying the input embedding, a position-dependent bias is added to the attention scores.

{{< katex displayMode=true >}}
s_{ij}
=
\frac{q_i^\top k_j}{\sqrt{d_k}}
+b(i-j)
{{< /katex >}}

This allows the attention mechanism to account explicitly for the relative separation between queries and keys.

T5 is an example of an architecture that uses learned relative position biases.

### Rotary Positional Embedding (RoPE)

RoPE introduces positional information by rotating pairs of components in the query and key vectors according to their positions.

In simplified notation:

{{< katex displayMode=true >}}
\begin{aligned}
q_i'&=R_iq_i\\[8pt]
k_j'&=R_jk_j
\end{aligned}
{{< /katex >}}

The resulting dot product becomes:

{{< katex displayMode=true >}}
\begin{aligned}
(q_i')^\top k_j'
&=q_i^\top R_i^\top R_jk_j\\[8pt]
&=q_i^\top R_{j-i}k_j
\end{aligned}
{{< /katex >}}

The relative position of the tokens is incorporated directly into the query-key interaction.

RoPE is used in many decoder-only language model families, including Llama.

### Attention With Linear Biases (ALiBi)

ALiBi introduces a distance-dependent penalty into causal attention scores.

For an attention head h and an allowed key position j:

{{< katex displayMode=true >}}
s_{ij}^{(h)}
=
\frac{q_i^\top k_j}{\sqrt{d_k}}
-m_h(i-j),
\qquad j\leq i
{{< /katex >}}

Here, m_h is a head-specific positive slope.

More distant past tokens receive a larger negative positional bias.

Unlike sinusoidal encoding and learned absolute embeddings, ALiBi does not require a positional vector to be added to the token embedding.

| Method | Where positional information is introduced |
|---|---|
| Sinusoidal encoding | Input embeddings |
| Learned absolute embeddings | Input embeddings |
| Relative positional bias | Attention scores |
| RoPE | Query and key vectors |
| ALiBi | Attention scores |

These mechanisms aim to solve broadly the same problem, but differ in where and how they make positional information available to the model.

## Are Explicit Positional Encodings Always Necessary?

The lecture also raises an interesting question: is it possible to train a Transformer without explicitly providing positional encodings?

For an ordinary bidirectional Transformer encoder, the permutation equivariance property makes token order ambiguous in the absence of some position-dependent mechanism.

A causal decoder is a slightly different case.

The causal mask already provides an asymmetry between positions.

The first token can only attend to itself, whereas later tokens have access to increasingly long prefixes.

{{< katex displayMode=true >}}
A_{ij}=0
\qquad\text{for }j>i
{{< /katex >}}

This means that causal attention introduces some information about ordering even without explicit positional embeddings.

There has been research into training causal Transformers without additional positional encodings, sometimes referred to as NoPE architectures.

The important distinction is that the absence of an explicit positional embedding does not necessarily imply the absence of all positional information.

Whether that implicit information is sufficient depends on the architecture, training objective, dataset and required sequence lengths.

We should therefore avoid treating the positional encoding mechanism of the original Transformer as a mandatory design for every language model.
