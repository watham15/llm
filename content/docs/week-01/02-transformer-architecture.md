---
title: "L2 — Attention Is All You Need"
weight: 20
---

# Attention Is All You Need

## Moving Away from RNNs

In the previous lecture, we saw how introducing attention into an encoder-decoder architecture allows the decoder to look at different parts of the input sequence while generating an output.

Although attention solves the problem of compressing an entire sequence into a fixed-length context vector, the underlying architecture is still recurrent.

For an RNN, the hidden state at any given position is dependent on the hidden state at the previous position.

{{< katex displayMode=true >}}
h_t = f(W_xx_t + W_hh_{t-1} + b)
{{< /katex >}}

Computing the hidden state at position 5 requires us to first compute the hidden states at positions 1 through 4. Even when we have access to the entire input sequence, we cannot process all its tokens independently.

This raises an interesting question. If attention already allows us to establish relationships between different positions in a sequence, do we really need recurrence?

This is essentially the idea behind the Transformer architecture introduced in the 2017 paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## The Transformer Architecture

The original Transformer follows an encoder-decoder architecture, similar to the sequence-to-sequence models discussed earlier.

However, instead of using recurrent networks, it primarily relies on attention mechanisms and feed-forward neural networks.

The encoder consists of:

- Self-attention
- Position-wise feed-forward networks

The decoder consists of:

- Masked self-attention
- Encoder-decoder attention (cross-attention)
- Position-wise feed-forward networks

The original Transformer uses six encoder layers and six decoder layers.

Unlike an RNN, the encoder does not have to process input tokens one after another. All positions within an encoder layer can be processed in parallel.

The decoder, however, still generates tokens autoregressively during inference.

## The Need for Contextual Representations

Consider the following two sentences:

> The animal didn't cross the street because it was too tired.

> The animal didn't cross the street because it was congested.

In the first sentence, the word *it* refers to the animal. In the second sentence, it refers to the street.

If we were using a conventional word embedding, the initial embedding for *it* would be identical in both sentences.

{{< katex displayMode=true >}}
e_{\text{it}}^{(1)} = e_{\text{it}}^{(2)}
{{< /katex >}}

What we want instead is a representation that changes depending on the surrounding words.

{{< katex displayMode=true >}}
h_{\text{it}}^{(1)} \neq h_{\text{it}}^{(2)}
{{< /katex >}}

An RNN achieves this by passing information through its hidden states. A Transformer achieves this through self-attention.

The idea is to construct a new representation of each token using information from the other tokens in the sequence.

## Self-Attention

Suppose we have an input sequence consisting of \(T\) tokens, represented by their embeddings.

{{< katex displayMode=true >}}
H = [h_1,h_2,\ldots,h_T]
{{< /katex >}}

To obtain a contextual representation of the token at position \(i\), we compute a weighted combination of the representations in the sequence.

{{< katex displayMode=true >}}
s_i = \sum_{j=1}^{T}\alpha_{ij}h_j
{{< /katex >}}

Here, \(\alpha_{ij}\) represents how much attention the token at position \(i\) pays to the token at position \(j\).

The attention weights are normalized such that:

{{< katex displayMode=true >}}
\begin{aligned}
\alpha_{ij} &\geq 0 \\[8pt]
\sum_{j=1}^{T}\alpha_{ij} &= 1
\end{aligned}
{{< /katex >}}

In the actual Transformer implementation, this weighted combination is performed over projected value vectors rather than directly over the original embeddings. We will look at that in the next lecture.

### The Attention Matrix

For a sequence of three tokens, we could have an attention matrix such as:

{{< katex displayMode=true >}}
A =
\begin{bmatrix}
0.6 & 0.3 & 0.1 \\
0.2 & 0.5 & 0.3 \\
0.1 & 0.7 & 0.2
\end{bmatrix}
{{< /katex >}}

Each row corresponds to the token whose representation we are updating. Each column corresponds to a token from which information is being collected.

From the first row, we can write:

{{< katex displayMode=true >}}
\begin{aligned}
s_1 &= 0.6h_1 + 0.3h_2 + 0.1h_3 \\[8pt]
s_2 &= 0.2h_1 + 0.5h_2 + 0.3h_3 \\[8pt]
s_3 &= 0.1h_1 + 0.7h_2 + 0.2h_3
\end{aligned}
{{< /katex >}}

Notice that the attention matrix need not be symmetric. The first token may pay considerable attention to the second token, while the second token may not pay as much attention to the first.

For a sequence of length \(T\), the self-attention matrix has dimensions:

{{< katex displayMode=true >}}
A\in\mathbb{R}^{T\times T}
{{< /katex >}}

Every token can establish a direct relationship with every other token, regardless of how far apart they are in the sequence.

## Revisiting the Earlier Example

Coming back to the sentences involving the animal and the street, we would expect the contextual representation of *it* to depend more on the animal in the first sentence and on the street in the second.

An illustrative set of attention weights might look like this:

| Attended word | It was tired | It was congested |
|---|---:|---:|
| animal | 0.70 | 0.15 |
| street | 0.15 | 0.70 |
| Remaining words combined | 0.15 | 0.15 |

These are hypothetical attention weights, not values obtained from a trained Transformer.

Through training, the model learns which information from the surrounding tokens is useful for constructing a representation.

It is worth noting that attention does not necessarily correspond to grammatical or semantic relationships that humans can interpret. Resolving the meaning of a pronoun is simply one way to understand what contextualization can achieve.

## From Additive Attention to Self-Attention

Recall the scoring function used in additive attention:

{{< katex displayMode=true >}}
e_{tj} =
v_a^\top
\tanh(U_as_{t-1}+W_ah_j)
{{< /katex >}}

We are essentially doing the following:

1. Applying a linear transformation to the decoder hidden state.
2. Applying another linear transformation to the encoder hidden state.
3. Adding the resulting vectors.
4. Applying a nonlinear activation.
5. Taking a dot product with a learned vector.

The alignment scores are then passed through a softmax function.

{{< katex displayMode=true >}}
\alpha_{tj} =
\frac{\exp(e_{tj})}
{\sum_{k=1}^{T}\exp(e_{tk})}
{{< /katex >}}

The Transformer takes a different approach. Instead of computing alignment scores through an additional nonlinear network, we can project the input representations into separate vector spaces and calculate similarities through dot products.

## Query, Key and Value

Rather than using the same token representation for every operation, we derive three different representations from each input embedding.

{{< katex displayMode=true >}}
\begin{aligned}
q_i &= W_Qh_i \\[8pt]
k_i &= W_Kh_i \\[8pt]
v_i &= W_Vh_i
\end{aligned}
{{< /katex >}}

These are known as the query, key and value vectors.

- **Query:** Represents the information a token is looking for.
- **Key:** Represents the information a token can be matched against.
- **Value:** Contains the information that will actually be passed to other tokens.

The query and key vectors are used to determine how relevant two tokens are to one another. The value vectors are then combined according to the resulting attention weights.

A simple analogy would be searching for something in a database. We use a query to find matching keys and retrieve their associated values.

The important distinction is that we do not retrieve just one value. We obtain a weighted combination of multiple values.

The matrices \(W_Q\), \(W_K\) and \(W_V\) are learned during training. They are not manually designed to capture particular linguistic relationships.

## Self-Attention and Cross-Attention

The distinction between self-attention and cross-attention lies in where the query, key and value vectors come from.

### Self-Attention

The queries, keys and values are all derived from the same input sequence.

In the encoder, this allows every input token to collect information from the other input tokens.

{{< katex displayMode=true >}}
\begin{aligned}
Q &= XW_Q \\[8pt]
K &= XW_K \\[8pt]
V &= XW_V
\end{aligned}
{{< /katex >}}

For an input sequence of length \(T\):

{{< katex displayMode=true >}}
A_{\text{self}}\in\mathbb{R}^{T\times T}
{{< /katex >}}

### Cross-Attention

The queries come from one sequence, while the keys and values come from another.

In the original Transformer decoder, the queries are derived from the decoder representations, while the keys and values are derived from the encoder outputs.

{{< katex displayMode=true >}}
\begin{aligned}
Q &= X_{\text{decoder}}W_Q \\[8pt]
K &= X_{\text{encoder}}W_K \\[8pt]
V &= X_{\text{encoder}}W_V
\end{aligned}
{{< /katex >}}

If the encoder sequence has length \(T\) and the decoder sequence has length \(U\), the attention matrix becomes:

{{< katex displayMode=true >}}
A_{\text{cross}}\in\mathbb{R}^{U\times T}
{{< /katex >}}

| | Self-Attention | Cross-Attention |
|---|---|---|
| Queries | Same sequence | Decoder sequence |
| Keys | Same sequence | Encoder sequence |
| Values | Same sequence | Encoder sequence |
| Purpose | Contextualization | Information retrieval from another sequence |

## Why Remove Recurrence?

Consider two tokens located at opposite ends of a long sentence.

In a recurrent network, information from the first token has to travel through multiple intermediate hidden states before reaching the last token.

In self-attention, the two tokens can interact directly through their query and key vectors.

For a sequence of length \(T\):

| Property | RNN | Self-Attention |
|---|---|---|
| Sequential operations across positions | O(T) | O(1) per layer |
| Maximum interaction path length | O(T) | O(1) per layer |
| Parallel processing of positions | Limited | Yes |

This does not mean that self-attention is computationally free. Since every token interacts with every other token, standard full self-attention has a quadratic dependence on sequence length.

{{< katex displayMode=true >}}
\text{Number of attention scores} = T^2
{{< /katex >}}

Doubling the sequence length results in four times as many attention scores.

Transformers therefore exchange the sequential bottleneck of recurrent networks for a computation that is highly parallelizable but becomes increasingly expensive for long sequences.
