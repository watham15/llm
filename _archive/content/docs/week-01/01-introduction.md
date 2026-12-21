
---
title: "L1 — Introduction to Transformers"
weight: 10
---

# Introduction to Transformers

Before getting into Transformers, it helps to understand why we needed them in the first place.

RNNs were already quite good at tasks such as machine translation, text summarization and image captioning. The problem wasn't necessarily their ability to understand sequences, but rather how they processed those sequences.

The main motivation behind Transformers was to retain the contextual understanding of RNNs while getting rid of their sequential nature of computation.

## Building blocks of neural networks

Most neural network architectures are built by repeatedly using a fundamental operation.

| Architecture | Building block |
|---|---|
| Feed-forward neural network | Weighted aggregation followed by a nonlinearity |
| CNN | Convolution |
| RNN | Recurrent computation |
| Transformer | Attention and feed-forward networks |

For instance, a simple neuron in a feed-forward network performs the following computation:

{{< katex displayMode=true >}}
y=\phi(Wx+b)
{{< /katex >}}

Understanding these individual operations makes it much easier to understand what happens when we stack multiple layers together. In the case of Transformers, the operation we are particularly interested in is attention.

## Word embeddings and context

A word embedding is essentially a numerical representation of a word or token.

For example, the word "movie" could initially be represented by a vector such as:

{{< katex displayMode=true >}}
x_{\text{movie}}=
\begin{bmatrix}
0.2\\
0.7\\
-0.4
\end{bmatrix}
{{< /katex >}}

These embeddings could come from Word2Vec, GloVe, FastText, or simply be randomly initialized and learned during training.

If we have a vocabulary containing `V` tokens, and each token has an embedding of dimension `d`, our embedding matrix would be:

{{< katex displayMode=true >}}
E\in\mathbb{R}^{V\times d}
{{< /katex >}}

Each token ID corresponds to a row in this matrix.

The issue with static word embeddings is that the same word may have different meanings depending on where it appears.

Consider:

- I deposited money in the bank.
- I sat beside the river bank.

The initial embedding of "bank" is the same in both sentences. However, we would ideally want its final representation to reflect the context in which it is being used.

This is what we mean by a **contextual embedding**.

## How RNNs capture context

Consider the sentence:

> I enjoyed the movie Transformers.

An RNN processes this sentence one word at a time. At every time step, it takes the current word embedding and the hidden state from the previous time step.

{{< katex displayMode=true >}}
h_t=f(h_{t-1},x_t)
{{< /katex >}}

For a vanilla RNN, this function can be written as:

{{< katex displayMode=true >}}
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
{{< /katex >}}

The computation for our sentence would therefore look something like this:

{{< katex displayMode=true >}}
\begin{aligned}
h_1&=f(h_0,x_1)\\[6pt]
h_2&=f(h_1,x_2)\\[6pt]
h_3&=f(h_2,x_3)\\[6pt]
h_4&=f(h_3,x_4)\\[6pt]
h_5&=f(h_4,x_5)
\end{aligned}
{{< /katex >}}

Here, the subscript indicates the position of the word in the input sequence.

By the time the RNN processes "movie", its hidden state already contains information from "I enjoyed the". The representation of "movie" is no longer just its original word embedding.

The obvious limitation here is that the RNN has not yet seen the word "Transformers".

### Bidirectional RNNs

One way around this limitation is to process the sentence in both directions.

The forward RNN processes the input from left to right, while the backward RNN processes it from right to left.

{{< katex displayMode=true >}}
\begin{aligned}
\overrightarrow{h_t}
&=f(x_t,\overrightarrow{h_{t-1}})\\[8pt]
\overleftarrow{h_t}
&=g(x_t,\overleftarrow{h_{t+1}})
\end{aligned}
{{< /katex >}}

We can then concatenate the two hidden states.

{{< katex displayMode=true >}}
h_t=
\begin{bmatrix}
\overrightarrow{h_t}\\
\overleftarrow{h_t}
\end{bmatrix}
{{< /katex >}}

This gives us a representation that incorporates information from both before and after the current word.

However, we still have the same computational problem. Each RNN needs to process its respective sequence one step at a time.

## The problem with sequential computation

Something worth noticing is that the entire input sentence was available to us from the beginning.

We weren't waiting for the next word to arrive. Yet, because of the recurrent equation, we couldn't compute the representation of the fifth word without first computing the fourth, third, second and first.

The contextual understanding provided by recurrence is useful. The sequential dependency that comes with it is what we would like to remove.

This distinction becomes particularly important when training large models on GPUs, where we want to perform as many computations in parallel as possible.

## Sequence-to-sequence models

A sequence-to-sequence model takes an input sequence and produces another sequence, which may have a different length.

Machine translation is a good example of this.

The architecture consists of two parts: an encoder and a decoder.

### Encoder

The encoder processes the input sequence and produces a series of hidden states.

{{< katex displayMode=true >}}
h_1,h_2,\ldots,h_T
{{< /katex >}}

In the basic encoder-decoder architecture, we take the final hidden state and use it as the representation of the entire sentence.

{{< katex displayMode=true >}}
c=h_T
{{< /katex >}}

This is referred to as the context vector, thought vector or concept vector.

### Decoder

The decoder takes this representation and starts generating the output sequence.

In a simplified encoder-decoder model, its initial state is given by the final encoder state.

{{< katex displayMode=true >}}
\begin{aligned}
s_0&=h_T\\[8pt]
s_t&=f_{\text{dec}}(s_{t-1},E_y[y_{t-1}])
\end{aligned}
{{< /katex >}}

The decoder's hidden state is then used to predict a distribution over the target vocabulary.

{{< katex displayMode=true >}}
p(y_t\mid y_{<t},x)
=
\operatorname{softmax}(W_os_t+b_o)
{{< /katex >}}

Unlike the encoder, the decoder does not initially have access to the complete sequence that it needs to generate. During inference, the next token depends on the tokens generated so far.

## Problems with the basic encoder-decoder architecture

There are two things to consider here.

First, the entire input sentence is being compressed into a single fixed-length vector. As the sentence becomes longer, retaining all the relevant information in that vector becomes more difficult.

Second, there is no explicit mechanism for the decoder to identify which part of the input sentence is relevant while generating a particular output word.

Consider the translation example used in the lecture:

> I enjoyed the movie Transformers.

The corresponding Tamil translation is approximately:

> Naan transfarmar padaththai rasiththen.

While generating "Naan", we would ideally want the decoder to focus more on "I". While generating "rasiththen", it should focus more on "enjoyed".

Instead of providing the decoder with a single representation of the entire sentence, what if we allowed it to access every encoder hidden state?

This is where attention comes in.

## Attention in RNNs

Rather than discarding all the intermediate encoder states and retaining only the final one, we keep the entire collection.

{{< katex displayMode=true >}}
H=[h_1,h_2,\ldots,h_T]
{{< /katex >}}

Once these hidden states are computed, we no longer need to run the encoder again for each decoding step.

At each decoder time step, we calculate a new context vector by taking a weighted sum of the encoder hidden states.

{{< katex displayMode=true >}}
c_t=\sum_{j=1}^{T}\alpha_{tj}h_j
{{< /katex >}}

Here:

- `t` denotes the current decoder time step.
- `j` denotes a position in the input sequence.
- The attention coefficient determines how much information from that input position contributes to the context vector.

The context vector is no longer fixed. It changes depending on what the decoder is currently trying to generate.

### Computing attention scores

To determine the relevance of each encoder state, we compare it with the previous decoder hidden state.

{{< katex displayMode=true >}}
e_{tj}
=
\operatorname{score}(s_{t-1},h_j)
{{< /katex >}}

One possible way of calculating this score is additive attention.

{{< katex displayMode=true >}}
e_{tj}
=
v_a^\top
\tanh(U_as_{t-1}+W_ah_j)
{{< /katex >}}

There are two separate linear transformations here, one for the decoder state and another for the encoder state. The resulting vectors are added, passed through tanh and finally multiplied by a learnable scoring vector.

What we get at the end is a scalar telling us how relevant a particular encoder state is to the current decoder context.

### From scores to attention weights

The scores obtained from the previous equation could be any real number. To turn them into a distribution over the input words, we apply softmax.

{{< katex displayMode=true >}}
\alpha_{tj}
=
\frac{\exp(e_{tj})}
{\sum_{k=1}^{T}\exp(e_{tk})}
{{< /katex >}}

The resulting attention weights satisfy two important properties:

{{< katex displayMode=true >}}
\begin{aligned}
\alpha_{tj}&\geq0\\[8pt]
\sum_{j=1}^{T}\alpha_{tj}&=1
\end{aligned}
{{< /katex >}}

A larger weight means that the corresponding encoder state receives a larger coefficient when constructing the context vector.

### Calculating the context vector

Suppose we have three encoder hidden states, each of dimension two. We can represent them as columns of a matrix.

{{< katex displayMode=true >}}
H=
\begin{bmatrix}
1&3&2\\
2&1&4
\end{bmatrix}
\qquad
\alpha=
\begin{bmatrix}
0.2\\
0.7\\
0.1
\end{bmatrix}
{{< /katex >}}

The context vector can be calculated through a simple matrix-vector multiplication.

{{< katex displayMode=true >}}
\begin{aligned}
c&=H\alpha\\[10pt]
&=
\begin{bmatrix}
1&3&2\\
2&1&4
\end{bmatrix}
\begin{bmatrix}
0.2\\
0.7\\
0.1
\end{bmatrix}\\[10pt]
&=
\begin{bmatrix}
0.2+2.1+0.2\\
0.4+0.7+0.4
\end{bmatrix}\\[10pt]
&=
\begin{bmatrix}
2.5\\
1.5
\end{bmatrix}
\end{aligned}
{{< /katex >}}

The second encoder state receives the largest weight, so its representation contributes more heavily to the resulting context vector.

At the next decoding step, the attention distribution may change, producing a different context vector from the same collection of encoder states.

## Attention and word alignment

For an input sequence of length `T` and an output sequence of length `U`, we can arrange the attention weights into a matrix.

{{< katex displayMode=true >}}
A=
\begin{bmatrix}
\alpha_{11}&\alpha_{12}&\cdots&\alpha_{1T}\\
\alpha_{21}&\alpha_{22}&\cdots&\alpha_{2T}\\
\vdots&\vdots&\ddots&\vdots\\
\alpha_{U1}&\alpha_{U2}&\cdots&\alpha_{UT}
\end{bmatrix}
\in\mathbb{R}^{U\times T}
{{< /katex >}}

Each row corresponds to an output word, and each column corresponds to an input word.

For our translation example, the attention weights might look something like this:

| | I | enjoyed | the | movie | Transformers |
|---|---:|---:|---:|---:|---:|
| Naan | **0.80** | 0.05 | 0.05 | 0.05 | 0.05 |
| transfarmar | 0.05 | 0.05 | 0.05 | 0.10 | **0.75** |
| padaththai | 0.04 | 0.06 | 0.10 | **0.70** | 0.10 |
| rasiththen | 0.05 | **0.80** | 0.05 | 0.05 | 0.05 |

These are illustrative values, not actual attention weights obtained from a trained model.

Notice how different output words receive more information from different input words. The largest weights roughly correspond to the alignment we would expect from the translation.

This is often visualized using an attention heatmap.

Although attention weights can reveal interesting relationships, they are not necessarily a complete explanation of the model's predictions.

## Can attention be parallelized?

Consider the equation for an attention score again.

{{< katex displayMode=true >}}
e_{tj}
=
\operatorname{score}(s_{t-1},h_j)
{{< /katex >}}

At a particular decoder time step, we already have access to every encoder state and the previous decoder hidden state.

Suppose we are at time step four. Can we compute all of the following scores simultaneously?

{{< katex displayMode=true >}}
e_{41},e_{42},e_{43},\ldots,e_{4T}
{{< /katex >}}

Yes, because calculating one of these scores does not require the result of another.

However, can we simultaneously compute all attention scores for time steps three, four and five?

Not in a conventional recurrent decoder.

The attention scores for time step four depend on the third decoder state. Computing that state requires completing the preceding recurrent computations.

So we have managed to parallelize attention across the input positions at a fixed decoder time step, but recurrence still prevents us from parallelizing all the time steps.

## Vanishing and exploding gradients

Another issue with recurrent models is the difficulty of propagating gradients across many time steps.

For a recurrent computation, backpropagation involves repeatedly multiplying Jacobian matrices.

Let:

{{< katex displayMode=true >}}
J_i=
\frac{\partial h_i}{\partial h_{i-1}}
{{< /katex >}}

Using the chain rule:

{{< katex displayMode=true >}}
\frac{\partial h_t}{\partial h_s}
=
J_tJ_{t-1}\cdots J_{s+1}
{{< /katex >}}

If these repeated products progressively shrink the gradient, we encounter the vanishing gradient problem. Information from earlier time steps becomes difficult to learn.

If they progressively increase its magnitude, we encounter the exploding gradient problem, which can make training unstable.

Architectures such as LSTMs and GRUs help alleviate some of these issues. They do not, however, remove the sequential nature of recurrence.

## What we want from a new architecture

At this point, the problem is fairly clear.

We want to retain the contextual representations provided by recurrent models, as well as the ability to focus on relevant words through attention.

What we would like to remove is the requirement for each input representation to depend on the computation of the previous one.

If we could compute attention between input words using representations that are already available, rather than recurrent hidden states that arrive one at a time, we could potentially compute the contextual representations of all input positions in parallel.

This is essentially the motivation behind Transformers.
