---
title: "L6 — Inside the Transformer Decoder"
weight: 20
---

# Inside the Transformer Decoder

Until now, most of our discussion has been about the encoder and how self-attention helps construct contextualized representations of an input sequence.

The decoder has a slightly different job. It needs to generate an output sequence using both the information provided by the encoder and the tokens that have already been generated.

In the context of machine translation, the encoder processes the source sentence, while the decoder generates the translated sentence.

Consider an English-to-Tamil translation:

> I enjoyed the film Transformer.

> Naan transformer padaththai rasithen.

While generating the Tamil sentence, the decoder needs to know what has already been generated in Tamil, as well as what the original English sentence means.

These two requirements are handled by two separate attention mechanisms.

## Structure of a Decoder Layer

The original Transformer contains six decoder layers, each consisting of three main sublayers:

1. Masked multi-head self-attention.
2. Multi-head cross-attention.
3. Position-wise feed-forward network.

Compare this with the encoder, which contains only self-attention and a feed-forward network.

The additional cross-attention mechanism is what allows the decoder to interact with the encoder.

Each decoder layer also contains residual connections and layer normalization around its sublayers, which we will discuss in more detail in the subsequent lectures.

## Input to the Decoder

The encoder receives the source sentence, whereas the decoder receives the target sentence shifted by one position during training.

For the translation example, the decoder input and expected output would look something like this:

| Decoder input | Expected prediction |
|---|---|
| `<GO>` | Naan |
| Naan | transformer |
| transformer | padaththai |
| padaththai | rasithen |
| rasithen | `<EOS>` |

The special token `<GO>` indicates the beginning of the output sequence, while `<EOS>` indicates its end.

Depending on the tokenizer and implementation, these tokens may also be referred to as BOS (Beginning of Sequence) and EOS (End of Sequence).

The objective is to predict the next token given the tokens that have appeared before it.

This is known as autoregressive modelling.

## Autoregressive Generation

Let the source sequence be:

{{< katex displayMode=true >}}
x=(x_1,x_2,\ldots,x_{T_{\text{enc}}})
{{< /katex >}}

And let the target sequence be:

{{< katex displayMode=true >}}
y=(y_1,y_2,\ldots,y_{T_{\text{dec}}})
{{< /katex >}}

The conditional probability of generating the entire target sequence is:

{{< katex displayMode=true >}}
\boxed{
P(y\mid x)
=
\prod_{t=1}^{T_{\text{dec}}}
P(y_t\mid y_{<t},x)
}
{{< /katex >}}

Written in expanded form:

{{< katex displayMode=true >}}
\begin{aligned}
P(y\mid x)
={}&P(y_1\mid x)\\
&\times P(y_2\mid y_1,x)\\
&\times P(y_3\mid y_1,y_2,x)\\
&\times\cdots
\end{aligned}
{{< /katex >}}

Every prediction depends on the source sentence and the previously available target tokens.

This also establishes an important restriction: while predicting a token, the decoder must not have access to future target tokens.

## Encoder and Decoder Representations

The source and target sequences need not have the same length.

For example, translating a sentence from English to Tamil can produce an output containing a different number of tokens.

We will use separate symbols for their lengths.

| Symbol | Meaning |
|---|---|
| T_enc | Number of encoder input tokens |
| T_dec | Number of decoder input tokens |
| d_model | Model dimension |
| d_k | Query and key dimension per head |
| d_v | Value dimension per head |

Let the final output of the encoder stack be:

{{< katex displayMode=true >}}
E=
\begin{bmatrix}
e_1^\top\\
e_2^\top\\
\vdots\\
e_{T_{\text{enc}}}^\top
\end{bmatrix}
\in\mathbb{R}^{T_{\text{enc}}\times d_{\text{model}}}
{{< /katex >}}

The input to the first decoder layer is:

{{< katex displayMode=true >}}
H=
\begin{bmatrix}
h_1^\top\\
h_2^\top\\
\vdots\\
h_{T_{\text{dec}}}^\top
\end{bmatrix}
\in\mathbb{R}^{T_{\text{dec}}\times d_{\text{model}}}
{{< /katex >}}

In the first decoder layer, H consists of the target token embeddings with positional information added to them.

In subsequent decoder layers, H represents the output of the previous layer.

## Masked Multi-Head Self-Attention

The first operation performed by the decoder is self-attention on the target sequence.

As before, we construct query, key and value vectors from the input.

For an individual attention head:

{{< katex displayMode=true >}}
\begin{aligned}
Q_1&=HW_{Q_1}\\[8pt]
K_1&=HW_{K_1}\\[8pt]
V_1&=HW_{V_1}
\end{aligned}
{{< /katex >}}

The resulting dimensions are:

{{< katex displayMode=true >}}
\begin{aligned}
Q_1,K_1&\in\mathbb{R}^{T_{\text{dec}}\times d_k}\\[8pt]
V_1&\in\mathbb{R}^{T_{\text{dec}}\times d_v}
\end{aligned}
{{< /katex >}}

So far, this is identical to the self-attention mechanism used in the encoder.

The difference lies in how we calculate the attention weights.

During training, the entire target sentence is already available to us. If we performed ordinary self-attention, every target token would be able to attend to every other target token, including words that have not yet been generated at that point.

This would give the decoder access to information that it will not have during inference.

We prevent this using a causal mask.

### The Causal Mask

For a target sequence containing five input tokens:

{{< katex displayMode=true >}}
M=
\begin{bmatrix}
0&-\infty&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty&-\infty\\
0&0&0&-\infty&-\infty\\
0&0&0&0&-\infty\\
0&0&0&0&0
\end{bmatrix}
{{< /katex >}}

More generally:

{{< katex displayMode=true >}}
M_{ij}=
\begin{cases}
0,&j\leq i\\
-\infty,&j>i
\end{cases}
{{< /katex >}}

We add this matrix to the scaled attention scores before applying softmax.

{{< katex displayMode=true >}}
A_1=
\operatorname{softmax}
\left(
\frac{Q_1K_1^\top}{\sqrt{d_k}}+M
\right)
{{< /katex >}}

Since:

{{< katex displayMode=true >}}
e^{-\infty}=0
{{< /katex >}}

The masked positions receive zero attention weight.

The output of a single masked attention head is:

{{< katex displayMode=true >}}
Z_1=
\operatorname{softmax}
\left(
\frac{Q_1K_1^\top}{\sqrt{d_k}}+M
\right)V_1
{{< /katex >}}

We perform this computation across all the attention heads, concatenate their outputs and apply the output projection.

Let S denote the resulting decoder representations.

{{< katex displayMode=true >}}
S\in\mathbb{R}^{T_{\text{dec}}\times d_{\text{model}}}
{{< /katex >}}

Each row of S contains information from the corresponding decoder input token and the tokens preceding it, but not from later positions.

We will return to the details of teacher forcing and masking in Lecture 9.

## Why Self-Attention Alone Is Not Enough

Imagine that we are translating an English sentence into Tamil.

Suppose the decoder has generated the word *Naan* so far.

Masked self-attention allows the decoder to understand what has already been generated. However, it does not tell the decoder what the original English sentence contains.

Without some interaction with the encoder, the decoder would essentially behave like an independent language model. It might produce grammatically correct Tamil, but the generated sentence would not necessarily be a translation of the given English sentence.

We need a way for the decoder to retrieve relevant information from the encoder representations.

This is where cross-attention comes in.

## Multi-Head Cross-Attention

The idea behind cross-attention is fairly similar to self-attention. The main difference is where we obtain the query, key and value vectors.

In self-attention, all three come from the same sequence.

In cross-attention:

- Queries come from the decoder representations.
- Keys come from the encoder representations.
- Values also come from the encoder representations.

Why arrange them this way?

Recall that a query represents the token for which we are trying to construct a new representation. The keys and values belong to the tokens from which we want to retrieve information.

Since we want to update the decoder representations using information from the encoder, the decoder provides the queries and the encoder provides the keys and values.

Let S be the output of the masked self-attention sublayer and E be the output of the final encoder layer.

{{< katex displayMode=true >}}
\begin{aligned}
Q_2&=SW_{Q_2}\\[8pt]
K_2&=EW_{K_2}\\[8pt]
V_2&=EW_{V_2}
\end{aligned}
{{< /katex >}}

Notice that S and E are different matrices. They may even contain different numbers of tokens.

The resulting attention operation is:

{{< katex displayMode=true >}}
\boxed{
Z_2=
\operatorname{softmax}
\left(
\frac{Q_2K_2^\top}{\sqrt{d_k}}
\right)V_2
}
{{< /katex >}}

The decoder query at position i can collect information from any valid token in the source sentence.

For an individual decoder position:

{{< katex displayMode=true >}}
z_i=
\sum_{j=1}^{T_{\text{enc}}}
\alpha_{ij}v_j
{{< /katex >}}

Where:

{{< katex displayMode=true >}}
\alpha_{ij}=
\frac{
\exp(q_i^\top k_j/\sqrt{d_k})
}{
\displaystyle\sum_{r=1}^{T_{\text{enc}}}
\exp(q_i^\top k_r/\sqrt{d_k})
}
{{< /katex >}}

The normalization is performed across the encoder positions because those are the positions from which the decoder is retrieving information.

## Dimensions of Cross-Attention

One of the easier ways to distinguish self-attention from cross-attention is by looking at their matrix dimensions.

The decoder provides a sequence of length T_dec:

{{< katex displayMode=true >}}
S\in\mathbb{R}^{T_{\text{dec}}\times d_{\text{model}}}
{{< /katex >}}

The encoder provides a sequence of length T_enc:

{{< katex displayMode=true >}}
E\in\mathbb{R}^{T_{\text{enc}}\times d_{\text{model}}}
{{< /katex >}}

For an individual attention head:

{{< katex displayMode=true >}}
\begin{aligned}
W_{Q_2},W_{K_2}
&\in\mathbb{R}^{d_{\text{model}}\times d_k}\\[8pt]
W_{V_2}
&\in\mathbb{R}^{d_{\text{model}}\times d_v}
\end{aligned}
{{< /katex >}}

The query projection becomes:

{{< katex displayMode=true >}}
\underbrace{S}_{T_{\text{dec}}\times d_{\text{model}}}
\underbrace{W_{Q_2}}_{d_{\text{model}}\times d_k}
=
\underbrace{Q_2}_{T_{\text{dec}}\times d_k}
{{< /katex >}}

The key and value projections have dimensions:

{{< katex displayMode=true >}}
\begin{aligned}
K_2&\in\mathbb{R}^{T_{\text{enc}}\times d_k}\\[8pt]
V_2&\in\mathbb{R}^{T_{\text{enc}}\times d_v}
\end{aligned}
{{< /katex >}}

The attention score matrix is:

{{< katex displayMode=true >}}
\underbrace{Q_2}_{T_{\text{dec}}\times d_k}
\underbrace{K_2^\top}_{d_k\times T_{\text{enc}}}
=
\underbrace{B}_{T_{\text{dec}}\times T_{\text{enc}}}
{{< /katex >}}

And the output is:

{{< katex displayMode=true >}}
\underbrace{A_2}_{T_{\text{dec}}\times T_{\text{enc}}}
\underbrace{V_2}_{T_{\text{enc}}\times d_v}
=
\underbrace{Z_2}_{T_{\text{dec}}\times d_v}
{{< /katex >}}

The number of output representations is determined by the number of queries, not the number of keys or values.

This is exactly what we want. We are updating the decoder representations, so the output must contain one representation for every decoder input position.

### Example With Unequal Sequence Lengths

Suppose we have the following configuration:

| Quantity | Value |
|---|---:|
| Source sequence length | 5 |
| Target sequence length | 4 |
| Model dimension | 512 |
| Number of heads | 8 |
| Head dimension | 64 |

The dimensions within a single cross-attention head become:

| Matrix | Dimensions |
|---|---|
| Encoder representations | 5 × 512 |
| Decoder representations | 4 × 512 |
| Queries | 4 × 64 |
| Keys | 5 × 64 |
| Values | 5 × 64 |
| Attention scores | 4 × 5 |
| Attention weights | 4 × 5 |
| Output of one head | 4 × 64 |
| Concatenated heads | 4 × 512 |
| Final projected output | 4 × 512 |

The attention matrix is rectangular rather than square.

## Numerical Example of Cross-Attention

Suppose the encoder has produced representations for three tokens, and the decoder currently contains two token positions.

For simplicity, let the projected query, key and value vectors have dimension two.

{{< katex displayMode=true >}}
Q=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
\qquad
K=
\begin{bmatrix}
1&0\\
0&1\\
1&1
\end{bmatrix}
{{< /katex >}}

The encoder value matrix is:

{{< katex displayMode=true >}}
V=
\begin{bmatrix}
2&0\\
0&2\\
1&1
\end{bmatrix}
{{< /katex >}}

First, calculate the compatibility scores:

{{< katex displayMode=true >}}
\begin{aligned}
QK^\top
&=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
\begin{bmatrix}
1&0&1\\
0&1&1
\end{bmatrix}
\\[12pt]
&=
\begin{bmatrix}
1&0&1\\
0&1&1
\end{bmatrix}
\end{aligned}
{{< /katex >}}

Since the query and key dimensions are two, we divide the scores by the square root of two.

{{< katex displayMode=true >}}
\frac{QK^\top}{\sqrt{2}}
\approx
\begin{bmatrix}
0.7071&0&0.7071\\
0&0.7071&0.7071
\end{bmatrix}
{{< /katex >}}

Applying row-wise softmax:

{{< katex displayMode=true >}}
A\approx
\begin{bmatrix}
0.4011&0.1978&0.4011\\
0.1978&0.4011&0.4011
\end{bmatrix}
{{< /katex >}}

Finally, multiply the attention weights by the encoder value matrix.

{{< katex displayMode=true >}}
\begin{aligned}
Z&=AV\\[8pt]
&\approx
\begin{bmatrix}
0.4011&0.1978&0.4011\\
0.1978&0.4011&0.4011
\end{bmatrix}
\begin{bmatrix}
2&0\\
0&2\\
1&1
\end{bmatrix}
\\[12pt]
&\approx
\begin{bmatrix}
1.2033&0.7967\\
0.7967&1.2033
\end{bmatrix}
\end{aligned}
{{< /katex >}}

We started with two decoder queries and three encoder values.

The result contains two updated decoder representations, with information gathered from all three encoder positions.

## Does Cross-Attention Require Causal Masking?

In ordinary machine translation, the complete source sentence is known before generation begins.

The decoder is therefore allowed to attend to every valid source token, irrespective of the current target position.

We do not generally apply a causal mask to encoder-decoder cross-attention.

Padding masks may still be required to prevent attention from being paid to artificial padding tokens.

The distinction is that a causal mask prevents access to future information, while a padding mask prevents access to positions that do not correspond to meaningful input tokens.

| Attention mechanism | Causal mask | Padding mask when needed |
|---|---|---|
| Encoder self-attention | No | Yes |
| Decoder self-attention | Yes | Yes |
| Encoder-decoder cross-attention | Normally no | Yes |

## Position-Wise Feed-Forward Network

After cross-attention, the decoder has access to both the previously generated target tokens and the source sequence.

These updated representations are then passed through a feed-forward network.

The operation is identical to the one used in the encoder.

{{< katex displayMode=true >}}
\operatorname{FFN}(z)
=
\operatorname{ReLU}(zW_1+b_1)W_2+b_2
{{< /katex >}}

For the original Transformer:

{{< katex displayMode=true >}}
\begin{aligned}
W_1&\in\mathbb{R}^{512\times2048}\\[8pt]
W_2&\in\mathbb{R}^{2048\times512}
\end{aligned}
{{< /katex >}}

The dimensions change as follows:

{{< katex displayMode=true >}}
T_{\text{dec}}\times512
\longrightarrow
T_{\text{dec}}\times2048
\longrightarrow
T_{\text{dec}}\times512
{{< /katex >}}

The network is applied independently to every decoder position, using the same weights.

By the end of the decoder layer, the number of token positions and the model dimension are both unchanged.

## A Complete Decoder Layer

Including the residual connections and layer normalization operations, the original Transformer decoder can be expressed as follows.

First, masked self-attention:

{{< katex displayMode=true >}}
H_1=
\operatorname{LayerNorm}
\left(
H+\operatorname{MaskedMHA}(H)
\right)
{{< /katex >}}

Then, cross-attention:

{{< katex displayMode=true >}}
H_2=
\operatorname{LayerNorm}
\left(
H_1+\operatorname{CrossMHA}(H_1,E)
\right)
{{< /katex >}}

Finally, the feed-forward network:

{{< katex displayMode=true >}}
H_3=
\operatorname{LayerNorm}
\left(
H_2+\operatorname{FFN}(H_2)
\right)
{{< /katex >}}

Dropout has been omitted here for simplicity.

Every intermediate representation outside the internal feed-forward expansion has dimensions:

{{< katex displayMode=true >}}
H,H_1,H_2,H_3
\in\mathbb{R}^{T_{\text{dec}}\times d_{\text{model}}}
{{< /katex >}}

This allows us to stack multiple decoder layers without modifying the dimensions of their inputs or outputs.

## Stacking Decoder Layers

The original Transformer uses six decoder layers.

{{< katex displayMode=true >}}
\begin{aligned}
H^{(0)}&=X_{\text{decoder}}\\[8pt]
H^{(1)}&=\operatorname{Decoder}_1(H^{(0)},E)\\[8pt]
H^{(2)}&=\operatorname{Decoder}_2(H^{(1)},E)\\[8pt]
&\;\vdots\\[8pt]
H^{(6)}&=\operatorname{Decoder}_6(H^{(5)},E)
\end{aligned}
{{< /katex >}}

An important detail here is that every decoder layer has access to the output of the final encoder layer.

We are not connecting the first encoder layer specifically to the first decoder layer, the second encoder layer to the second decoder layer, and so on.

Instead, the final encoder representation E is supplied to the cross-attention mechanism in every decoder layer.

The encoder representations are shared, but every decoder layer has its own trainable cross-attention projection matrices.

## Why Masking Is Required at Every Decoder Layer

It might seem that masking in the first decoder layer should be sufficient. After all, we have already ensured that the first layer does not look at future tokens.

However, consider four decoder input positions.

After the first masked self-attention operation:

- Position 1 contains information from position 1.
- Position 2 contains information from positions 1 and 2.
- Position 3 contains information from positions 1, 2 and 3.
- Position 4 contains information from positions 1, 2, 3 and 4.

Now suppose we remove masking from the second decoder layer.

Position 2 would be able to attend to the representation at position 4.

But that representation already contains information from positions 3 and 4, which position 2 is not supposed to know about.

Even though the first layer followed the causal constraint, the second layer would indirectly introduce future information.

This is why the causal mask must be applied to decoder self-attention in every layer of the stack.

It is not enough to mask just the original input.

## Decoder Output Layer

After passing through all six decoder layers, we obtain a contextualized representation for every input position.

{{< katex displayMode=true >}}
H^{(6)}
\in\mathbb{R}^{T_{\text{dec}}\times512}
{{< /katex >}}

However, a 512-dimensional hidden representation is not yet a prediction over the vocabulary.

Suppose the target vocabulary contains 37,000 tokens.

For every decoder position, we want to obtain a vector containing one score for each of those tokens.

We introduce a linear projection:

{{< katex displayMode=true >}}
W_D\in\mathbb{R}^{512\times37000}
{{< /katex >}}

Applying the projection:

{{< katex displayMode=true >}}
L=H^{(6)}W_D+b_D
{{< /katex >}}

The resulting dimensions are:

{{< katex displayMode=true >}}
\underbrace{H^{(6)}}_{T_{\text{dec}}\times512}
\underbrace{W_D}_{512\times37000}
=
\underbrace{L}_{T_{\text{dec}}\times37000}
{{< /katex >}}

The values in L are referred to as logits.

They are unnormalized scores, not probabilities.

To convert them into a probability distribution over the target vocabulary, we apply softmax independently at each decoder position.

{{< katex displayMode=true >}}
P(y_t=v\mid y_{<t},x)
=
\frac{\exp(L_{t,v})}
{\displaystyle\sum_{u=1}^{|\mathcal V|}
\exp(L_{t,u})}
{{< /katex >}}

During training, we obtain predictions for all target positions in parallel.

During autoregressive inference, we primarily use the distribution corresponding to the last available position to generate the next token.

## Counting Decoder Parameters

We already calculated the parameter count of an encoder layer in Week 1.

A decoder layer contains an additional multi-head attention mechanism, so its parameter count is naturally larger.

Consider the original Transformer configuration.

| Hyperparameter | Value |
|---|---:|
| Model dimension | 512 |
| Number of attention heads | 8 |
| Head dimension | 64 |
| FFN intermediate dimension | 2048 |
| Number of decoder layers | 6 |
| Example vocabulary size | 37,000 |

Following the counting convention used in the lecture, we initially exclude attention biases and layer normalization parameters.

### Masked Self-Attention

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{self}}
&=4d_{\text{model}}^2\\[8pt]
&=4(512)^2\\[8pt]
&=1,048,576
\end{aligned}
{{< /katex >}}

### Cross-Attention

The cross-attention layer also has query, key, value and output projection matrices.

Since the encoder and decoder share the same model dimension in the original architecture:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{cross}}
&=4d_{\text{model}}^2\\[8pt]
&=1,048,576
\end{aligned}
{{< /katex >}}

Even though queries and keys come from different sequences, the number of projection weights is the same.

### Feed-Forward Network

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{FFN}}
&=2(512)(2048)+2048+512\\[8pt]
&=2,099,712
\end{aligned}
{{< /katex >}}

### Total Parameters per Decoder Layer

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{decoder}}
&=P_{\text{self}}+P_{\text{cross}}+P_{\text{FFN}}\\[8pt]
&=1,048,576+1,048,576+2,099,712\\[8pt]
&=4,196,864
\end{aligned}
{{< /katex >}}

This is approximately 4.2 million parameters per decoder layer.

Across six layers:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{decoder stack}}
&=6\times4,196,864\\[8pt]
&=25,181,184
\end{aligned}
{{< /katex >}}

### Vocabulary Projection

The output projection contains:

{{< katex displayMode=true >}}
\begin{aligned}
P_{W_D}&=512\times37000\\[8pt]
&=18,944,000
\end{aligned}
{{< /katex >}}

That is nearly 19 million weights in just the final vocabulary projection.

Including its bias:

{{< katex displayMode=true >}}
P_{\text{output}}
=
18,944,000+37,000
=
18,981,000
{{< /katex >}}

This is why vocabulary size can have such a significant effect on the parameter count of a language model.

| Component | Approximate parameters |
|---|---:|
| Six encoder layers | 18.89 million |
| Six decoder layers | 25.18 million |
| Vocabulary output weights | 18.94 million |
| **Subtotal** | **63.01 million** |

The lecture describes the overall architecture as having roughly 65 million parameters. This subtotal is close to that estimate, but it is not a complete model count.

Exact counts depend on the vocabulary sizes, embedding matrices, weight sharing, biases and layer normalization parameters.

In particular, embedding matrices and vocabulary projection weights may be shared rather than counted as independent parameters.

### Including All Biases and Layer Normalization

For completeness, a decoder layer with two attention mechanisms, a two-layer FFN and three affine layer normalization operations has:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{attention}}
&=8d_{\text{model}}^2+8d_{\text{model}}\\[10pt]
P_{\text{FFN}}
&=2d_{\text{model}}d_{\text{ff}}
+d_{\text{ff}}+d_{\text{model}}\\[10pt]
P_{\text{LN}}
&=6d_{\text{model}}
\end{aligned}
{{< /katex >}}

Adding everything together:

{{< katex displayMode=true >}}
\boxed{
P_{\text{decoder}}
=
8d_{\text{model}}^2
+2d_{\text{model}}d_{\text{ff}}
+d_{\text{ff}}
+15d_{\text{model}}
}
{{< /katex >}}

For the original Transformer dimensions, this gives:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{decoder}}&=4,204,032\\[8pt]
P_{\text{decoder stack}}&=25,224,192
\end{aligned}
{{< /katex >}}

## Training Versus Inference

During training, the correct target sentence is available to us. We can feed the entire shifted target sequence into the decoder, apply causal masking and calculate predictions at every position simultaneously.

During inference, the correct target sequence is not available.

The decoder must start with a beginning-of-sequence token, generate a token, append it to its input and repeat the process until an end-of-sequence token or another stopping condition is reached.

There is a mismatch between these two situations.

During training with teacher forcing, the model is always given the correct preceding tokens. During inference, it has to work with its own previous predictions, which may contain errors.

This mismatch is commonly referred to as exposure bias.

The lecture suggests gradually moving from ground-truth inputs to using the model's own predictions during training. This is related to a family of training techniques known as scheduled sampling.

It is worth noting that scheduled sampling is not a mandatory part of standard Transformer training. Many language models are trained entirely using teacher-forced next-token prediction.

We will revisit the training objective and the role of teacher forcing in Lecture 9.
