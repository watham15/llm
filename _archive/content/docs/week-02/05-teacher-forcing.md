---
title: "L9 — Teacher Forcing and Masked Attention"
weight: 50
---

# Teacher Forcing and Masked Attention

The Transformer decoder is designed to generate sequences autoregressively.

During training, however, we already have access to the correct output sequence. This gives us an opportunity to train the decoder more efficiently than simply asking it to generate an entire sequence from scratch.

There are two related concepts we need to understand here:

- Teacher forcing, which determines what is provided as the decoder input during training.
- Causal masking, which determines which parts of that input the decoder is allowed to access.

## Autoregressive Sequence Generation

Consider a machine translation task.

The encoder receives an English sentence:

> I enjoyed the film Transformer.

The corresponding target sentence is:

> Naan transformer padaththai rasithen.

The decoder begins with a special beginning-of-sequence token, which we will refer to as `<GO>`.

At the first step, it generates a prediction using the encoder representations and the `<GO>` token.

It then takes that prediction, appends it to the decoder input and generates the next token.

Ideally, the generated sequence would proceed as follows:

| Step | Available decoder input | Prediction |
|---:|---|---|
| 1 | `<GO>` | Naan |
| 2 | `<GO>` Naan | transformer |
| 3 | `<GO>` Naan transformer | padaththai |
| 4 | `<GO>` Naan transformer padaththai | rasithen |
| 5 | `<GO>` Naan transformer padaththai rasithen | `<EOS>` |

The model repeatedly uses its previous predictions to generate subsequent predictions.

Mathematically:

{{< katex displayMode=true >}}
P(y\mid x)
=
\prod_{t=1}^{T}
P(y_t\mid y_{<t},x)
{{< /katex >}}

This is the same conditional probability factorization discussed in Lecture 6.

## What Happens at the Beginning of Training?

Suppose we have just initialized a Transformer and are passing its first training batch through the network.

At this stage, the weights are essentially untrained.

When the decoder receives the `<GO>` token, there is no particular reason why it should predict the correct first word of the translation.

It may produce an entirely unrelated token.

If we use this incorrect prediction as the input for the next step, the model now has to predict the next word using an incorrect prefix.

If that prediction is also incorrect, the error continues to accumulate.

The problem is not simply that the model makes an incorrect prediction. Incorrect predictions are expected during training, and the loss function exists to deal with them.

The problem is that we are repeatedly conditioning subsequent predictions on prefixes that may bear very little resemblance to the correct target sequence.

This becomes particularly difficult early in training, when the model has not yet learned meaningful generation behaviour.

Since we already have the correct target sequence in our training dataset, why not use it?

## Teacher Forcing

Teacher forcing refers to the practice of providing the correct previous target token as an input to the decoder instead of using the model's previous prediction.

Suppose the correct first word is *Naan*, but the decoder predicts an unrelated token.

We still calculate the loss for that incorrect prediction.

However, for the next decoder position, we provide *Naan*, since that is the correct preceding token.

The decoder can therefore focus on learning the next prediction under a meaningful target prefix.

Formally, let the correct target sequence be:

{{< katex displayMode=true >}}
y^*=(y_1^*,y_2^*,\ldots,y_T^*)
{{< /katex >}}

During teacher-forced training, the model predicts:

{{< katex displayMode=true >}}
P_\theta(y_t\mid y_{<t}^*,x)
{{< /katex >}}

The preceding tokens come from the ground-truth sequence.

During autoregressive inference, the corresponding distribution is:

{{< katex displayMode=true >}}
P_\theta(y_t\mid \hat{y}_{<t},x)
{{< /katex >}}

Where the preceding tokens are the model's own generated predictions.

The prediction mechanism is the same. What changes is the source of the preceding target tokens.

## Teacher Forcing Does Not Mean Ignoring Incorrect Predictions

This is an important distinction.

Even though an incorrect prediction is not fed back as the next decoder input, it still contributes to the training loss.

Suppose the correct target token is *Naan* and the model assigns the following probabilities:

| Token | Predicted probability |
|---|---:|
| Naan | 0.10 |
| transformer | 0.20 |
| rasithen | 0.05 |
| Another token | 0.65 |

The model's most probable prediction is incorrect.

Since the probability assigned to the correct word is only 0.10, the cross-entropy loss is:

{{< katex displayMode=true >}}
\begin{aligned}
\mathcal L
&=-\log P_\theta(y^*)\\[8pt]
&=-\log(0.10)\\[8pt]
&\approx2.3026
\end{aligned}
{{< /katex >}}

This loss is used to update the network parameters through backpropagation.

For the next token prediction, however, the input is still the ground-truth token *Naan*.

We are using the model's predictions to calculate the loss, but not using its incorrectly generated tokens as subsequent training inputs.

## Why Not Feed the Entire Target Sentence?

Teacher forcing suggests that we should provide the correct target tokens to the decoder.

Since Transformers can process sequence positions in parallel, we might as well provide the complete target sentence at once.

But there is an obvious problem.

If the decoder is allowed to attend to the entire correct translation, including future tokens, the prediction task becomes trivial.

While predicting the second token, the decoder could simply attend to the second token already present somewhere in its input.

It could learn to copy information from the provided target sequence rather than learning to generate a translation from the source sentence and previously available target tokens.

During inference, these future tokens will not be available.

We therefore need a way to provide the entire target sequence during training without allowing individual positions to access information they should not see.

This is exactly what causal masking allows us to do.

## Shifting the Target Sequence

Before constructing the mask, we need to understand how the target sequence is aligned with the predictions.

Consider a target sequence containing four words:

{{< katex displayMode=true >}}
y_1,y_2,y_3,y_4
{{< /katex >}}

We append an end-of-sequence token to define where generation should stop.

The decoder input and training labels become:

{{< katex displayMode=true >}}
\begin{aligned}
X_{\text{dec}}
&=[\text{GO},y_1,y_2,y_3,y_4]\\[10pt]
Y_{\text{target}}
&=[y_1,y_2,y_3,y_4,\text{EOS}]
\end{aligned}
{{< /katex >}}

The decoder input is the target sequence shifted to the right by one position.

For our translation example:

| Position | Decoder input | Target label |
|---:|---|---|
| 0 | `<GO>` | Naan |
| 1 | Naan | transformer |
| 2 | transformer | padaththai |
| 3 | padaththai | rasithen |
| 4 | rasithen | `<EOS>` |

Each position is responsible for predicting the next token, not reproducing its own input.

This also explains why the decoder is allowed to attend to its current input position. The token appearing at that position is already part of the known prefix, while the prediction target is the following token.

## Masked Self-Attention

Recall that regular self-attention computes:

{{< katex displayMode=true >}}
Z=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
{{< /katex >}}

For a sequence containing T tokens, the attention score matrix is:

{{< katex displayMode=true >}}
B=
\frac{QK^\top}{\sqrt{d_k}}
\in\mathbb{R}^{T\times T}
{{< /katex >}}

Every row corresponds to a query position, and every column corresponds to a key position.

Without masking, the query at any position can attend to every key.

This is permitted in an ordinary bidirectional encoder, but not in an autoregressive decoder.

For a decoder containing five input positions, the allowed attention relationships are:

| Query position | `<GO>` | Naan | transformer | padaththai | rasithen |
|---|---:|---:|---:|---:|---:|
| `<GO>` | Yes | No | No | No | No |
| Naan | Yes | Yes | No | No | No |
| transformer | Yes | Yes | Yes | No | No |
| padaththai | Yes | Yes | Yes | Yes | No |
| rasithen | Yes | Yes | Yes | Yes | Yes |

The allowed positions form a lower triangular pattern.

Our objective is to ensure that all the disallowed positions receive an attention weight of zero.

## Why Can't We Simply Set the Scores to Zero?

Suppose an unnormalized attention score matrix is:

{{< katex displayMode=true >}}
B=
\begin{bmatrix}
2&1&3\\
1&2&4\\
3&1&2
\end{bmatrix}
{{< /katex >}}

The first row corresponds to the first token.

It should only attend to itself.

A natural first attempt would be to set the forbidden entries to zero.

{{< katex displayMode=true >}}
B'=
\begin{bmatrix}
2&0&0\\
1&2&0\\
3&1&2
\end{bmatrix}
{{< /katex >}}

However, these are scores before softmax, not attention probabilities.

For the first row:

{{< katex displayMode=true >}}
\operatorname{softmax}([2,0,0])
=
\left[
\frac{e^2}{e^2+e^0+e^0},
\frac{e^0}{e^2+e^0+e^0},
\frac{e^0}{e^2+e^0+e^0}
\right]
{{< /katex >}}

Since:

{{< katex displayMode=true >}}
e^0=1
{{< /katex >}}

The result becomes approximately:

{{< katex displayMode=true >}}
\begin{bmatrix}
0.7870&0.1065&0.1065
\end{bmatrix}
{{< /katex >}}

The supposedly masked positions still receive nonzero attention weights.

Setting an attention score to zero does not set its softmax probability to zero.

We need a value whose exponential is zero.

{{< katex displayMode=true >}}
\lim_{x\to-\infty}e^x=0
{{< /katex >}}

This is why causal masking uses negative infinity.

## Constructing the Mask Matrix

For a sequence of length T, define:

{{< katex displayMode=true >}}
M_{ij}=
\begin{cases}
0,&j\leq i\\
-\infty,&j>i
\end{cases}
{{< /katex >}}

For five tokens:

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

The diagonal and lower triangular entries contain zeros because we want to preserve the original scores at those positions.

The upper triangular entries contain negative infinity because we want to eliminate attention to future positions.

The masked attention scores are:

{{< katex displayMode=true >}}
B_{\text{masked}}=
\frac{QK^\top}{\sqrt{d_k}}+M
{{< /katex >}}

After applying softmax:

{{< katex displayMode=true >}}
A=\operatorname{softmax}(B_{\text{masked}})
{{< /katex >}}

And the final attention output is:

{{< katex displayMode=true >}}
\boxed{
Z=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)V
}
{{< /katex >}}

An important implementation detail is that masking is applied to the scores before softmax.

## Numerical Example of Masked Attention

Consider a sequence of three tokens. Suppose the scaled scores have already been computed as:

{{< katex displayMode=true >}}
B=
\begin{bmatrix}
2&1&3\\
1&2&4\\
3&1&2
\end{bmatrix}
{{< /katex >}}

### Without Masking

Applying row-wise softmax gives:

{{< katex displayMode=true >}}
A_{\text{unmasked}}
\approx
\begin{bmatrix}
0.2447&0.0900&0.6652\\
0.0420&0.1142&0.8438\\
0.6652&0.0900&0.2447
\end{bmatrix}
{{< /katex >}}

The first token pays much of its attention to the third token, which is a future position.

This is exactly what we want to prevent.

### Add the Causal Mask

{{< katex displayMode=true >}}
M=
\begin{bmatrix}
0&-\infty&-\infty\\
0&0&-\infty\\
0&0&0
\end{bmatrix}
{{< /katex >}}

Adding it to the score matrix:

{{< katex displayMode=true >}}
\begin{aligned}
B_{\text{masked}}
&=B+M\\[10pt]
&=
\begin{bmatrix}
2&-\infty&-\infty\\
1&2&-\infty\\
3&1&2
\end{bmatrix}
\end{aligned}
{{< /katex >}}

### Apply Softmax

For the first row:

{{< katex displayMode=true >}}
\begin{aligned}
\alpha_{11}
&=\frac{e^2}{e^2+0+0}=1\\[10pt]
\alpha_{12}&=0\\[8pt]
\alpha_{13}&=0
\end{aligned}
{{< /katex >}}

For the second row:

{{< katex displayMode=true >}}
\begin{aligned}
\alpha_{21}
&=\frac{e^1}{e^1+e^2}
\approx0.2689\\[10pt]
\alpha_{22}
&=\frac{e^2}{e^1+e^2}
\approx0.7311\\[10pt]
\alpha_{23}&=0
\end{aligned}
{{< /katex >}}

The third row is unchanged because the last token can attend to all available positions.

The final attention matrix is:

{{< katex displayMode=true >}}
A_{\text{masked}}
\approx
\begin{bmatrix}
1&0&0\\
0.2689&0.7311&0\\
0.6652&0.0900&0.2447
\end{bmatrix}
{{< /katex >}}

We now have the desired lower triangular attention matrix.

Every row still sums to one, while the forbidden positions receive no attention.

## Effect of Masking on the Output Representations

Let the value matrix for the previous example be:

{{< katex displayMode=true >}}
V=
\begin{bmatrix}
2&0\\
0&2\\
1&1
\end{bmatrix}
{{< /katex >}}

The output is obtained by multiplying the masked attention matrix by V.

{{< katex displayMode=true >}}
Z=
A_{\text{masked}}V
{{< /katex >}}

For the first token:

{{< katex displayMode=true >}}
\begin{aligned}
z_1
&=1v_1+0v_2+0v_3\\[8pt]
&=
\begin{bmatrix}
2\\0
\end{bmatrix}
\end{aligned}
{{< /katex >}}

The first token receives absolutely no information from the second or third value vectors.

For the second token:

{{< katex displayMode=true >}}
\begin{aligned}
z_2
&=0.2689v_1+0.7311v_2\\[10pt]
&\approx
\begin{bmatrix}
0.5378\\
1.4622
\end{bmatrix}
\end{aligned}
{{< /katex >}}

Only the first and second values contribute to its representation.

The resulting output matrix, using unrounded weights for the calculation, is approximately:

{{< katex displayMode=true >}}
Z\approx
\begin{bmatrix}
2.0000&0.0000\\
0.5379&1.4621\\
1.5752&0.4248
\end{bmatrix}
{{< /katex >}}

The mathematical operation still allows us to process all three query positions together, but each position receives information only from the portion of the sequence it is permitted to see.

## Masked Attention as a Conditional Distribution

Without masking, attention weights are calculated using all sequence positions.

{{< katex displayMode=true >}}
\alpha_{ij}=
\frac{\exp(B_{ij})}
{\displaystyle\sum_{r=1}^{T}\exp(B_{ir})}
{{< /katex >}}

With causal masking, this simplifies to:

{{< katex displayMode=true >}}
\alpha_{ij}=
\begin{cases}
\displaystyle
\frac{\exp(B_{ij})}
{\sum_{r=1}^{i}\exp(B_{ir})},
&j\leq i
\\[16pt]
0,&j>i
\end{cases}
{{< /katex >}}

The important difference is not just that forbidden attention weights become zero.

The softmax denominator also excludes those positions.

The entire probability mass is redistributed among the allowed tokens.

This is why setting probabilities to zero after softmax, without renormalizing the remaining probabilities, is not equivalent to correct causal masking.

## Does the Mask Depend on the Input Sentence?

A causal mask depends on the sequence length and the required ordering constraint rather than the actual words in the sentence.

The mask for a five-token sentence is the same whether the sentence discusses Transformers, neural networks or something entirely unrelated.

For a batch containing sequences of equal padded length, the same causal mask can be broadcast across all examples.

It can also be broadcast across all attention heads.

The attention scores themselves vary across inputs and heads, but the causal constraint remains the same.

The mask is not a learned parameter matrix.

## Implementing Masked Self-Attention

The causal mask is straightforward to construct using PyTorch.

```python
import torch
import math


def masked_attention(Q, K, V):
    d_k = Q.shape[-1]
    T = Q.shape[-2]

    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(d_k)

    mask = torch.triu(
        torch.ones(
            T, T,
            device=Q.device,
            dtype=torch.bool
        ),
        diagonal=1
    )

    scores = scores.masked_fill(
        mask,
        float("-inf")
    )

    weights = torch.softmax(scores, dim=-1)

    output = weights @ V

    return output, weights
```

The `torch.triu()` operation constructs the upper triangular portion of a matrix.

Setting `diagonal=1` excludes the main diagonal. This means that a token can still attend to its own input position.

The boolean matrix marks all forbidden positions, and `masked_fill()` replaces those positions with negative infinity.

This example assumes self-attention with equal query and key sequence lengths and does not include padding masks.

Production attention implementations may handle causal masking internally rather than explicitly constructing the complete mask matrix.

## Does the Encoder Also Use Masks?

Although causal masking is associated with the decoder, masking itself is not exclusive to decoders.

Suppose we train a Transformer using a batch size of 64 and a maximum sequence length of 512.

Not every input sentence will contain exactly 512 tokens.

Shorter sequences are often padded so they can be stored in a single rectangular tensor.

For example:

```text
Sequence 1: I am learning about Transformers
Sequence 2: Attention is useful PAD PAD
Sequence 3: Machine learning PAD PAD PAD
```

The padding tokens do not contain useful sentence information.

We do not want real tokens to attend to them.

This is handled using a padding mask.

## Padding Masks

Consider the input sequence:

```text
I enjoyed the film PAD PAD
```

Its validity mask can be represented as:

{{< katex displayMode=true >}}
m=
\begin{bmatrix}
1&1&1&1&0&0
\end{bmatrix}
{{< /katex >}}

Where:

- 1 indicates a real token.
- 0 indicates a padding token.

The corresponding additive attention mask is:

{{< katex displayMode=true >}}
m_{\text{add}}=
\begin{bmatrix}
0&0&0&0&-\infty&-\infty
\end{bmatrix}
{{< /katex >}}

Broadcasting this across the query positions gives:

{{< katex displayMode=true >}}
M_{\text{pad}}=
\begin{bmatrix}
0&0&0&0&-\infty&-\infty\\
0&0&0&0&-\infty&-\infty\\
0&0&0&0&-\infty&-\infty\\
0&0&0&0&-\infty&-\infty\\
0&0&0&0&-\infty&-\infty\\
0&0&0&0&-\infty&-\infty
\end{bmatrix}
{{< /katex >}}

The last two columns receive zero attention weight after softmax.

Real query positions are prevented from gathering information from padding tokens.

The representations calculated at padding query positions can subsequently be ignored or excluded from the loss.

There is a subtle distinction here:

- Masking padding keys prevents other tokens from attending to padding.
- Ignoring padding query positions prevents their outputs from unnecessarily contributing to subsequent calculations or training objectives.

## Combining Causal and Padding Masks

In the decoder, both restrictions may be required.

A target sequence may contain padding, and real target tokens must also be prevented from accessing future positions.

The combined attention mask can be written as:

{{< katex displayMode=true >}}
M_{\text{combined}}
=
M_{\text{causal}}+M_{\text{pad}}
{{< /katex >}}

The attention weights become:

{{< katex displayMode=true >}}
A=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
+
M_{\text{causal}}
+
M_{\text{pad}}
\right)
{{< /katex >}}

Any position forbidden by either mask receives zero attention probability.

Care must be taken to avoid applying softmax to a row in which every entry is negative infinity. Such a row has no valid probability distribution and can produce NaN values unless handled explicitly by the implementation.

| | Causal mask | Padding mask |
|---|---|---|
| Prevents attention to | Future positions | Padding tokens |
| Depends on token positions | Yes | Yes |
| Depends on actual sequence lengths | Mainly the attention shape | Yes |
| Commonly used in encoder | No | Yes |
| Commonly used in decoder | Yes | Yes |
| Trainable | No | No |

## Why Teacher Forcing Enables Parallel Training

An RNN generates its hidden states sequentially.

Even if the entire target sentence is available during training, the RNN must still calculate:

{{< katex displayMode=true >}}
h_t=f(h_{t-1},x_t)
{{< /katex >}}

The calculation at position t depends on the hidden state at position t-1.

A Transformer does not have this recurrent dependency within an attention layer.

Since teacher forcing provides the correct target prefix at every position, all decoder input tokens are available simultaneously.

Causal masking ensures that each position can only use information from its permitted prefix.

Consequently, we can calculate the predictions for all target positions through batched matrix operations.

For a batch of B sequences containing T target positions, the final logits have shape:

{{< katex displayMode=true >}}
L\in\mathbb{R}^{B\times T\times|\mathcal V|}
{{< /katex >}}

Where the vocabulary dimension contains the scores for every possible next token.

The network still learns an autoregressive probability distribution, despite calculating its training predictions in parallel.

The causal dependency is enforced through the mask rather than a recurrent computation.

## Training Objective

For a target sequence:

{{< katex displayMode=true >}}
y^*=(y_1^*,y_2^*,\ldots,y_T^*)
{{< /katex >}}

The probability assigned by the model to the correct sequence is:

{{< katex displayMode=true >}}
P_\theta(y^*\mid x)
=
\prod_{t=1}^{T}
P_\theta(y_t^*\mid y_{<t}^*,x)
{{< /katex >}}

Training aims to maximize this conditional probability.

Taking the logarithm converts the product into a sum.

{{< katex displayMode=true >}}
\log P_\theta(y^*\mid x)
=
\sum_{t=1}^{T}
\log P_\theta(y_t^*\mid y_{<t}^*,x)
{{< /katex >}}

We usually formulate the training problem as minimizing the negative log-likelihood.

{{< katex displayMode=true >}}
\boxed{
\mathcal L
=
-\sum_{t=1}^{T}
\log P_\theta(y_t^*\mid y_{<t}^*,x)
}
{{< /katex >}}

This is equivalent to the sum of token-level cross-entropy losses when the targets are hard token labels.

For a single position:

{{< katex displayMode=true >}}
\mathcal L_t
=
-\sum_{v=1}^{|\mathcal V|}
y_{t,v}\log p_{t,v}
{{< /katex >}}

The target vector is one-hot, so only the probability of the correct target token contributes to the loss.

{{< katex displayMode=true >}}
\mathcal L_t=-\log p_{t,y_t^*}
{{< /katex >}}

Often, we report an average token-level loss rather than the sum.

{{< katex displayMode=true >}}
\mathcal L_{\text{mean}}
=
-\frac{1}{T}
\sum_{t=1}^{T}
\log P_\theta(y_t^*\mid y_{<t}^*,x)
{{< /katex >}}

## Numerical Example of the Training Loss

Suppose the model assigns the following probabilities to the correct next tokens:

| Correct target token | Assigned probability |
|---|---:|
| Naan | 0.80 |
| transformer | 0.60 |
| padaththai | 0.30 |
| rasithen | 0.90 |
| `<EOS>` | 0.70 |

The joint probability of the target sequence is:

{{< katex displayMode=true >}}
\begin{aligned}
P(y^*\mid x)
&=0.8\times0.6\times0.3\times0.9\times0.7\\[8pt]
&=0.09072
\end{aligned}
{{< /katex >}}

The negative log-likelihood is:

{{< katex displayMode=true >}}
\begin{aligned}
\mathcal L
=-[&
\log(0.8)+\log(0.6)\\
&+\log(0.3)+\log(0.9)+\log(0.7)]
\\[12pt]
&\approx2.4000
\end{aligned}
{{< /katex >}}

The mean cross-entropy loss is therefore:

{{< katex displayMode=true >}}
\begin{aligned}
\mathcal L_{\text{mean}}
&=\frac{2.4000}{5}\\[8pt]
&\approx0.4800
\end{aligned}
{{< /katex >}}

The third token contributes the largest individual loss because the model assigned it the lowest probability.

Notice that the loss depends on the probability assigned to the correct token, not simply whether the model's highest-probability prediction was correct.

## Ignoring Padding in the Loss

When training with padded target sequences, we should avoid calculating the language modelling loss on artificial padding tokens.

Let m_t be a binary validity indicator for each target position.

{{< katex displayMode=true >}}
m_t=
\begin{cases}
1,&\text{valid target token}\\
0,&\text{padding token}
\end{cases}
{{< /katex >}}

The mean loss over the valid tokens becomes:

{{< katex displayMode=true >}}
\boxed{
\mathcal L
=
-\frac{
\displaystyle\sum_{t=1}^{T}
m_t\log P_\theta(y_t^*\mid y_{<t}^*,x)
}{
\displaystyle\sum_{t=1}^{T}m_t
}
}
{{< /katex >}}

Padding tokens contribute neither to the summed loss nor to the number of valid tokens over which the loss is averaged.

In PyTorch, this can be handled using the `ignore_index` argument.

```python
from torch import nn

criterion = nn.CrossEntropyLoss(
    ignore_index=pad_token_id
)

loss = criterion(
    logits.reshape(-1, vocab_size),
    labels.reshape(-1)
)
```

CrossEntropyLoss expects unnormalized logits, so there is no need to manually apply softmax before passing the logits to this function.

## Training Versus Autoregressive Inference

During training, all correct target tokens are available.

The model can process the entire shifted target sequence in parallel while obeying the causal mask.

During inference, however, the target sentence has not yet been generated.

The model initially receives only the beginning-of-sequence token.

{{< katex displayMode=true >}}
\hat{y}_1\sim P_\theta(y_1\mid\text{GO},x)
{{< /katex >}}

After selecting a token, we append it to the decoder input.

{{< katex displayMode=true >}}
\hat{y}_2\sim
P_\theta(y_2\mid\text{GO},\hat{y}_1,x)
{{< /katex >}}

This process is repeated:

{{< katex displayMode=true >}}
\hat{y}_t\sim P_\theta(y_t\mid\hat{y}_{<t},x)
{{< /katex >}}

The sampling notation illustrates probabilistic generation. A decoder can also choose tokens deterministically through greedy decoding or use another generation strategy.

| Property | Training | Inference |
|---|---|---|
| Correct target sequence available | Yes | No |
| Teacher forcing | Typically yes | No |
| Source of previous target tokens | Ground truth | Generated predictions |
| Target positions processed | In parallel | Generated sequentially |
| Cross-entropy loss | Calculated | Not required for generation |
| Causal constraint | Yes | Yes |

Although inference is sequential across generated tokens, the computations within an individual Transformer layer can still benefit from parallelism.

## Exposure Bias

Teacher forcing makes training more efficient and provides meaningful prefixes for the model to learn from.

However, it introduces a difference between the conditions under which the model is trained and the conditions under which it generates text.

During training:

{{< katex displayMode=true >}}
P_\theta(y_t\mid y_{<t}^*,x)
{{< /katex >}}

During inference:

{{< katex displayMode=true >}}
P_\theta(y_t\mid\hat{y}_{<t},x)
{{< /katex >}}

The model is trained using correct prefixes but must generate using its own prefixes during inference.

If it makes an early mistake during generation, it may encounter a prefix unlike those it was trained on, which can lead to further mistakes.

This mismatch is known as exposure bias.

## Scheduled Sampling

One proposed way of reducing this mismatch is to gradually replace some ground-truth inputs with tokens predicted by the model during training.

For example:

| Stage of training | Ground-truth input probability |
|---|---:|
| Early training | 1.00 |
| Intermediate training | 0.75 |
| Later training | 0.50 |

These probabilities are illustrative rather than a recommended fixed schedule.

If the teacher forcing probability is p, the next training input can be described as:

{{< katex displayMode=true >}}
\tilde{y}_t=
\begin{cases}
y_t^*,&\text{with probability }p\\
\hat{y}_t,&\text{with probability }1-p
\end{cases}
{{< /katex >}}

Initially, teacher forcing allows the model to learn from correct target prefixes.

Later, feeding some of its own predictions exposes the model to the kinds of errors that may occur during inference.

This is related to scheduled sampling, as discussed briefly in Lecture 6.

However, generating model-dependent inputs during training can reduce the parallelism that makes Transformer training efficient. It can also introduce other optimization difficulties.

Standard autoregressive language model pretraining generally uses teacher-forced next-token prediction rather than requiring scheduled sampling.

## Teacher Forcing in Decoder-Only Language Models

The same concepts apply to decoder-only models such as GPT-style language models.

The main difference is that there is no separate encoder sequence conditioning the prediction.

The probability factorization becomes:

{{< katex displayMode=true >}}
P_\theta(x_1,\ldots,x_T)
=
\prod_{t=1}^{T}
P_\theta(x_t\mid x_{<t})
{{< /katex >}}

Consider the text:

> Transformers use attention mechanisms.

An illustrative next-token prediction training example looks like this:

| Input token | Target token |
|---|---|
| Transformers | use |
| use | attention |
| attention | mechanisms |
| mechanisms | . |

During training, the complete text is available, but the causal mask ensures that each position can only attend to its current and preceding input positions.

The objective is:

{{< katex displayMode=true >}}
\mathcal L
=
-\sum_{t=1}^{T}
\log P_\theta(x_t\mid x_{<t})
{{< /katex >}}

This objective is generally referred to as causal language modelling, or CLM.

It is the foundation of next-token prediction in autoregressive large language models.

## Formula Reference

### Autoregressive Conditional Probability

{{< katex displayMode=true >}}
P(y\mid x)
=
\prod_{t=1}^{T}
P(y_t\mid y_{<t},x)
{{< /katex >}}

### Causal Mask

{{< katex displayMode=true >}}
M_{ij}=
\begin{cases}
0,&j\leq i\\
-\infty,&j>i
\end{cases}
{{< /katex >}}

### Masked Scaled Dot-Product Attention

{{< katex displayMode=true >}}
\operatorname{Attention}(Q,K,V,M)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)V
{{< /katex >}}

### Token-Level Cross-Entropy

{{< katex displayMode=true >}}
\mathcal L_t=-\log p_{t,y_t^*}
{{< /katex >}}

### Sequence Negative Log-Likelihood

{{< katex displayMode=true >}}
\mathcal L
=
-\sum_{t=1}^{T}
\log P_\theta(y_t^*\mid y_{<t}^*,x)
{{< /katex >}}

### Causal Language Modelling Objective

{{< katex displayMode=true >}}
\mathcal L_{\text{CLM}}
=
-\sum_{t=1}^{T}
\log P_\theta(x_t\mid x_{<t})
{{< /katex >}}
