---
title: "L5 — Sinusoidal Positional Encoding"
weight: 10
---

# Sinusoidal Positional Encoding

## The Problem with Token Order

One thing we haven't properly accounted for in our discussion of self-attention is the order in which words appear in a sentence.

Consider these two sentences:

> The dog chased the cat.

> The cat chased the dog.

The words are identical, but the sentences mean completely different things.

In an RNN, positional information is inherently available because the sequence is processed one token at a time. The hidden state at a particular position depends on the hidden states that came before it.

With Transformers, we deliberately got rid of this sequential computation so that all input tokens could be processed in parallel. The downside is that self-attention, by itself, has no explicit notion of token order.

If we rearrange the input embeddings, unmasked self-attention simply produces a corresponding rearrangement of the output representations.

Let the input embedding matrix be:

{{< katex displayMode=true >}}
X=
\begin{bmatrix}
x_1^\top\\
x_2^\top\\
\vdots\\
x_T^\top
\end{bmatrix}
\in\mathbb{R}^{T\times d_{\text{model}}}
{{< /katex >}}

If we rearrange its rows using a permutation matrix P:

{{< katex displayMode=true >}}
X'=PX
{{< /katex >}}

The corresponding self-attention output becomes:

{{< katex displayMode=true >}}
\operatorname{SelfAttention}(PX)
=
P\operatorname{SelfAttention}(X)
{{< /katex >}}

This property is more precisely known as permutation equivariance.

The model can establish relationships between words, but without additional information, it cannot distinguish their original positions in the sentence.

We therefore need to explicitly introduce positional information into the input representations.

## Adding Positional Information

Suppose the maximum sequence length supported by our model is 256 and the embedding dimension is 512.

For each possible position, we construct a positional vector of dimension 512.

{{< katex displayMode=true >}}
\begin{aligned}
p_0&\in\mathbb{R}^{512}\\[8pt]
p_1&\in\mathbb{R}^{512}\\[8pt]
&\;\vdots\\[8pt]
p_{255}&\in\mathbb{R}^{512}
\end{aligned}
{{< /katex >}}

The positional vector is added to the embedding of the token appearing at that position.

{{< katex displayMode=true >}}
h'_j=h_j+p_j
{{< /katex >}}

Here:

- `j` is the position of the token in the sequence.
- `h_j` is the original token embedding.
- `p_j` is the positional encoding.
- `h'_j` is the representation containing both token and positional information.

For an entire sequence:

{{< katex displayMode=true >}}
\begin{aligned}
X&=E+P\\[10pt]
E,P,X&\in\mathbb{R}^{T\times d_{\text{model}}}
\end{aligned}
{{< /katex >}}

We add the vectors rather than concatenate them so that the resulting representation retains the original model dimension.

The first token of every sentence receives the same positional encoding for position 0, irrespective of what that token actually is.

Similarly, the second token receives the encoding for position 1, and so on.

The question now is how we should construct these positional vectors.

## What Makes a Good Positional Encoding?

There are a couple of properties we would ideally like the positional representations to have.

Firstly, the values should depend on the position itself. Otherwise, every token would receive essentially the same additional information.

Secondly, the representations should provide some notion of relative distance.

For example, positions 3 and 4 are adjacent to each other, while positions 3 and 50 are considerably farther apart. It would be useful if this relationship were reflected in their positional representations.

We would also prefer an encoding that:

- Keeps its values within a reasonable numerical range.
- Can accommodate different sequence lengths.
- Does not unnecessarily increase the model's parameter count.
- Allows the model to learn relationships between positions.

There are several ways of constructing such representations. The approach used in the original Transformer is based on sine and cosine functions.

## Sinusoidal Encoding

The idea is to represent every position using a combination of sinusoidal functions operating at different frequencies.

The original Transformer defines positional encodings as follows:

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

The notation can initially look more complicated than the actual operation.

| Symbol | Meaning |
|---|---|
| j | Position of the token in the sequence |
| i | Index of a sine-cosine dimension pair |
| 2i | Even embedding dimension |
| 2i + 1 | Odd embedding dimension |
| d_model | Model embedding dimension |
| 10000 | Constant controlling the range of frequencies |

For a 512-dimensional model, there are 256 pairs of sine and cosine values.

The even dimensions use sine, while the odd dimensions use cosine.

Both dimensions within a pair use the same frequency.

> The index i in these equations refers to a pair of dimensions, not the absolute column index. This distinction is important when implementing the formula.

We can write the complete positional vector as:

{{< katex displayMode=true >}}
p_j=
\begin{bmatrix}
\sin(j\omega_0)\\
\cos(j\omega_0)\\
\sin(j\omega_1)\\
\cos(j\omega_1)\\
\vdots\\
\sin(j\omega_{255})\\
\cos(j\omega_{255})
\end{bmatrix}
{{< /katex >}}

Where:

{{< katex displayMode=true >}}
\omega_i=
\frac{1}{10000^{2i/d_{\text{model}}}}
{{< /katex >}}

Each pair of dimensions therefore represents the position using a different frequency.

## Understanding the Encoding Numerically

### Position 0

Let us first calculate the positional encoding for the very first token of a sentence.

Since we are using zero-based indexing:

{{< katex displayMode=true >}}
j=0
{{< /katex >}}

For every even embedding dimension:

{{< katex displayMode=true >}}
PE(0,2i)
=
\sin\left(
\frac{0}{10000^{2i/d_{\text{model}}}}
\right)
=0
{{< /katex >}}

For every odd embedding dimension:

{{< katex displayMode=true >}}
PE(0,2i+1)
=
\cos\left(
\frac{0}{10000^{2i/d_{\text{model}}}}
\right)
=1
{{< /katex >}}

The positional encoding for the first token is consequently:

{{< katex displayMode=true >}}
p_0=
\begin{bmatrix}
0\\
1\\
0\\
1\\
\vdots\\
0\\
1
\end{bmatrix}
\in\mathbb{R}^{512}
{{< /katex >}}

It does not matter whether the first word of a sentence is *the*, *I*, *transformer*, or anything else. This same positional pattern is added to its token embedding.

### Position 4, Dimension 0

Consider the first embedding dimension of the token appearing at position 4.

Since dimension 0 is even, we use the sine function.

{{< katex displayMode=true >}}
\begin{aligned}
PE(4,0)
&=\sin\left(\frac{4}{10000^{0/512}}\right)\\[10pt]
&=\sin(4)\\[8pt]
&\approx-0.7568
\end{aligned}
{{< /katex >}}

Similarly, the next dimension uses cosine at the same frequency.

{{< katex displayMode=true >}}
\begin{aligned}
PE(4,1)&=\cos(4)\\[8pt]
&\approx-0.6536
\end{aligned}
{{< /katex >}}

All angles are measured in radians.

### Position 7, Dimension 32

The lecture also considers a smaller example with an embedding dimension of 64.

For dimension 32, the corresponding pair index is 16.

{{< katex displayMode=true >}}
\begin{aligned}
PE(7,32)
&=\sin\left(\frac{7}{10000^{32/64}}\right)\\[10pt]
&=\sin\left(\frac{7}{10000^{1/2}}\right)\\[10pt]
&=\sin\left(\frac{7}{100}\right)\\[10pt]
&=\sin(0.07)\\[8pt]
&\approx0.06994
\end{aligned}
{{< /katex >}}

The value in the next dimension is:

{{< katex displayMode=true >}}
\begin{aligned}
PE(7,33)&=\cos(0.07)\\[8pt]
&\approx0.99755
\end{aligned}
{{< /katex >}}

Notice how the sine value is relatively close to zero and the cosine value is close to one.

This becomes increasingly common in higher embedding dimensions when the position index is small, since the denominator grows as we move through the dimension pairs.

## Constructing a Positional Encoding Matrix

To make the calculation a little easier to follow, consider a Transformer with a model dimension of four and a sequence length of four.

{{< katex displayMode=true >}}
\begin{aligned}
d_{\text{model}}&=4\\[8pt]
T&=4
\end{aligned}
{{< /katex >}}

There are two pairs of embedding dimensions.

The frequency of the first pair is:

{{< katex displayMode=true >}}
\omega_0=\frac{1}{10000^{0/4}}=1
{{< /katex >}}

The frequency of the second pair is:

{{< katex displayMode=true >}}
\begin{aligned}
\omega_1
&=\frac{1}{10000^{2/4}}\\[8pt]
&=\frac{1}{100}\\[8pt]
&=0.01
\end{aligned}
{{< /katex >}}

For any position j, its encoding can now be written as:

{{< katex displayMode=true >}}
p_j=
\begin{bmatrix}
\sin(j)\\
\cos(j)\\
\sin(j/100)\\
\cos(j/100)
\end{bmatrix}
{{< /katex >}}

Calculating the encoding for positions 0 through 3 gives us:

{{< katex displayMode=true >}}
P\approx
\begin{bmatrix}
0.0000&1.0000&0.0000&1.0000\\
0.8415&0.5403&0.0100&0.9999\\
0.9093&-0.4161&0.0200&0.9998\\
0.1411&-0.9900&0.0300&0.9996
\end{bmatrix}
{{< /katex >}}

Each row corresponds to a position in the sequence, while each column corresponds to an embedding dimension.

Now suppose our original token embedding matrix is:

{{< katex displayMode=true >}}
E=
\begin{bmatrix}
0.2&0.4&0.6&0.8\\
0.1&0.3&0.5&0.7\\
0.4&0.2&0.8&0.6\\
0.5&0.6&0.7&0.8
\end{bmatrix}
{{< /katex >}}

Adding the positional encoding matrix gives:

{{< katex displayMode=true >}}
\begin{aligned}
X&=E+P\\[12pt]
&\approx
\begin{bmatrix}
0.2000&1.4000&0.6000&1.8000\\
0.9415&0.8403&0.5100&1.6999\\
1.3093&-0.2161&0.8200&1.5998\\
0.6411&-0.3900&0.7300&1.7996
\end{bmatrix}
\end{aligned}
{{< /katex >}}

This is what is passed into the encoder or decoder instead of the original token embeddings alone.

The original Transformer additionally scales the token embeddings by the square root of the model dimension before adding the positional encodings.

{{< katex displayMode=true >}}
X=\sqrt{d_{\text{model}}}\,E+P
{{< /katex >}}

We omitted this scaling in the numerical example to focus on the positional addition itself.

## Why Use Different Frequencies?

Consider these three functions:

{{< katex displayMode=true >}}
\begin{aligned}
f_1(x)&=\sin(x)\\[8pt]
f_2(x)&=\sin(x/2)\\[8pt]
f_3(x)&=\sin(x/10)
\end{aligned}
{{< /katex >}}

All three are sine functions, but they oscillate at different rates.

The first completes one cycle over an interval of 2π.

The second takes an interval of 4π to complete a cycle.

The third takes an interval of 20π.

Dividing the input to a sinusoidal function by a larger number reduces its frequency.

For the positional encoding function:

{{< katex displayMode=true >}}
\sin\left(
\frac{j}{10000^{2i/d_{\text{model}}}}
\right)
{{< /katex >}}

Increasing i increases the denominator and consequently decreases the frequency.

This means that lower embedding dimensions change relatively quickly as we move across token positions, while higher dimensions change much more slowly.

| Embedding dimensions | Behaviour across positions |
|---|---|
| Lower dimensions | Rapid oscillations |
| Middle dimensions | Moderate oscillations |
| Higher dimensions | Slow oscillations |

The faster-changing dimensions provide finer positional distinctions, while the slower-changing dimensions provide information over much longer ranges.

Instead of relying on a single number to represent a position, the model has access to an entire collection of periodic signals operating at different scales.

A useful analogy is the second, minute and hour hands of a clock. Each moves at a different rate, but their combined positions give us more information about time than any one hand provides individually.

## Why Not Just Use Sine?

A single sine function repeats periodically.

{{< katex displayMode=true >}}
\sin(x)=\sin(x+2\pi)
{{< /katex >}}

Sine is also not one-to-one within an individual cycle.

{{< katex displayMode=true >}}
\sin(\theta)=\sin(\pi-\theta)
{{< /katex >}}

Using both sine and cosine allows us to distinguish these different phases more effectively.

{{< katex displayMode=true >}}
\begin{bmatrix}
\sin(\theta)\\
\cos(\theta)
\end{bmatrix}
{{< /katex >}}

The combination represents a point on a unit circle.

There is nothing particularly special about assigning sine exclusively to even dimensions and cosine to odd dimensions. Reversing the assignment would also work, provided we consistently preserve the pairing.

What is useful is having both functions at each frequency.

Together with the different frequencies, these pairs provide a richer representation of position.

There is also a more interesting mathematical reason for using both functions, which has to do with representing relative positions.

## Encoding Relative Distance

Consider the sequence used in the lecture:

> I enjoyed the film Transformer.

We can assign positions to its five words.

| Word | Position |
|---|---:|
| I | 0 |
| enjoyed | 1 |
| the | 2 |
| film | 3 |
| Transformer | 4 |

The absolute positional distance between any two words is:

{{< katex displayMode=true >}}
D(i,j)=|i-j|
{{< /katex >}}

Constructing a distance matrix for this sentence:

{{< katex displayMode=true >}}
D=
\begin{bmatrix}
0&1&2&3&4\\
1&0&1&2&3\\
2&1&0&1&2\\
3&2&1&0&1\\
4&3&2&1&0
\end{bmatrix}
{{< /katex >}}

There are a few observations we can make here.

The diagonal contains zeros, since the distance of a position from itself is zero.

The matrix is symmetric.

{{< katex displayMode=true >}}
D(i,j)=D(j,i)
{{< /katex >}}

A word is equally distant from its immediate left and right neighbours.

For example:

{{< katex displayMode=true >}}
D(2,1)=D(2,3)=1
{{< /katex >}}

What we would like to see is some reflection of these properties in the distances between the positional encoding vectors themselves.

## Distance Between Sinusoidal Encodings

The Euclidean distance between the positional representations of positions a and b is:

{{< katex displayMode=true >}}
\|p_a-p_b\|_2
=
\sqrt{
\sum_{r=0}^{d_{\text{model}}-1}
\left(PE(a,r)-PE(b,r)\right)^2
}
{{< /katex >}}

Consider just one sine-cosine pair with frequency omega.

The squared distance contributed by that pair is:

{{< katex displayMode=true >}}
\begin{aligned}
D_i^2(a,b)
={}&
(\sin(a\omega)-\sin(b\omega))^2\\
&+
(\cos(a\omega)-\cos(b\omega))^2
\end{aligned}
{{< /katex >}}

Expanding the expression and applying the trigonometric identities:

{{< katex displayMode=true >}}
\begin{aligned}
\sin^2(x)+\cos^2(x)&=1\\[10pt]
\cos(x-y)&=\cos(x)\cos(y)+\sin(x)\sin(y)
\end{aligned}
{{< /katex >}}

We obtain:

{{< katex displayMode=true >}}
D_i^2(a,b)
=
2-2\cos((a-b)\omega)
{{< /katex >}}

Summing across all frequency pairs gives us:

{{< katex displayMode=true >}}
\boxed{
\|p_a-p_b\|_2^2
=
2\sum_{i=0}^{d_{\text{model}}/2-1}
\left[
1-\cos((a-b)\omega_i)
\right]
}
{{< /katex >}}

The interesting part is that the expression depends on the difference between the two positions, rather than their absolute values independently.

For example:

{{< katex displayMode=true >}}
\|p_0-p_4\|_2
=
\|p_{20}-p_{24}\|_2
{{< /katex >}}

Both pairs have the same relative separation.

Since cosine is an even function:

{{< katex displayMode=true >}}
\cos(-x)=\cos(x)
{{< /katex >}}

We also obtain:

{{< katex displayMode=true >}}
\|p_j-p_{j+k}\|_2
=
\|p_j-p_{j-k}\|_2
{{< /katex >}}

This accounts for the symmetry observed in the positional distance plots shown in the lecture.

One clarification is worth making here. Although nearby positions generally have similar encodings, sinusoidal encoding distances are not guaranteed to increase monotonically for all possible positional separations. The underlying functions are periodic.

The exact property we can establish mathematically is that the distance depends on relative displacement and is symmetric with respect to it.

## Dot Product Between Positional Encodings

There is another way of looking at this which is particularly relevant to attention, since attention uses dot products to calculate compatibility.

For a single sine-cosine pair:

{{< katex displayMode=true >}}
\begin{aligned}
&\sin(a\omega_i)\sin(b\omega_i)\\
&\qquad+\cos(a\omega_i)\cos(b\omega_i)\\[8pt]
&=\cos((a-b)\omega_i)
\end{aligned}
{{< /katex >}}

Therefore, the dot product between two complete positional encodings is:

{{< katex displayMode=true >}}
\boxed{
p_a^\top p_b
=
\sum_{i=0}^{d_{\text{model}}/2-1}
\cos((a-b)\omega_i)
}
{{< /katex >}}

Once again, the expression depends only on the relative separation between the positions.

This does not mean that the actual attention weights depend only on positional distance. The model uses token embeddings, positional encodings and learned projections together.

Rather, it means that the positional encoding itself contains a useful mathematical structure from which relative positional relationships can be learned.

## A Useful Property of Sine and Cosine

*Additional mathematical explanation beyond the lecture.*

One of the motivations for using sinusoidal positional encodings in the original Transformer is that the encoding of a position shifted by some fixed offset can be expressed as a linear transformation of the original positional encoding.

Recall the angle addition identities:

{{< katex displayMode=true >}}
\begin{aligned}
\sin(a+b)&=\sin(a)\cos(b)+\cos(a)\sin(b)\\[10pt]
\cos(a+b)&=\cos(a)\cos(b)-\sin(a)\sin(b)
\end{aligned}
{{< /katex >}}

For a position j and a displacement k:

{{< katex displayMode=true >}}
\begin{aligned}
\sin((j+k)\omega)
={}&\sin(j\omega)\cos(k\omega)\\
&+\cos(j\omega)\sin(k\omega)
\\[12pt]
\cos((j+k)\omega)
={}&\cos(j\omega)\cos(k\omega)\\
&-\sin(j\omega)\sin(k\omega)
\end{aligned}
{{< /katex >}}

We can express these two equations as a matrix multiplication.

{{< katex displayMode=true >}}
\begin{bmatrix}
\sin((j+k)\omega)\\
\cos((j+k)\omega)
\end{bmatrix}
=
\begin{bmatrix}
\cos(k\omega)&\sin(k\omega)\\
-\sin(k\omega)&\cos(k\omega)
\end{bmatrix}
\begin{bmatrix}
\sin(j\omega)\\
\cos(j\omega)
\end{bmatrix}
{{< /katex >}}

The transformation matrix depends on the displacement k and the frequency omega, but not on the original position j.

For the complete positional vector, these transformations can be combined into a block-diagonal matrix.

{{< katex displayMode=true >}}
p_{j+k}=R_kp_j
{{< /katex >}}

This gives us a way of relating positions through linear transformations.

In principle, it makes it possible for the model to learn patterns such as attending to a token a few positions away, regardless of where the current token happens to be in the sentence.

This is one of the more elegant properties of sinusoidal positional encoding.

## Comparing With One-Hot Positional Encoding

One alternative would be to assign a one-hot vector to every position.

For a sequence of four tokens:

{{< katex displayMode=true >}}
P_{\text{one-hot}}=
\begin{bmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}
{{< /katex >}}

Each position has a distinct representation, so the model can distinguish between them.

However, consider the Euclidean distance between positions 0 and 1.

{{< katex displayMode=true >}}
\begin{aligned}
\|p_0-p_1\|_2
&=\sqrt{(1-0)^2+(0-1)^2}\\[8pt]
&=\sqrt{2}
\end{aligned}
{{< /katex >}}

Now calculate the distance between positions 0 and 3:

{{< katex displayMode=true >}}
\|p_0-p_3\|_2=\sqrt{2}
{{< /katex >}}

More generally:

{{< katex displayMode=true >}}
\|p_i-p_j\|_2=
\begin{cases}
0,&i=j\\
\sqrt{2},&i\neq j
\end{cases}
{{< /katex >}}

The squared Euclidean distance is always two for distinct positions.

A token at position 1 and a token at position 100 are therefore equally distant from position 0 in the one-hot representation.

There is no inherent notion of relative proximity.

Another limitation is that the dimensionality of a direct one-hot positional representation depends on the number of positions we want to support.

Sinusoidal positional encoding avoids this by generating a vector of the model dimension for any position.

## Length and Dimensionality of Positional Encodings

The lecture visualizes positional encoding matrices using two configurations.

| Sequence length | Model dimension | Matrix dimensions |
|---:|---:|---:|
| 8 | 64 | 8 × 64 |
| 96 | 512 | 96 × 512 |

Both matrices are generated using exactly the same formula.

For a general sequence of length T:

{{< katex displayMode=true >}}
P\in\mathbb{R}^{T\times d_{\text{model}}}
{{< /katex >}}

We can generate a positional encoding matrix in advance for the maximum sequence length we intend to use.

For a maximum length of 256 and a model dimension of 512:

{{< katex displayMode=true >}}
P_{\max}\in\mathbb{R}^{256\times512}
{{< /katex >}}

This matrix contains:

{{< katex displayMode=true >}}
256\times512=131,072
{{< /katex >}}

numerical values.

However, none of these values are trainable.

If an input sentence contains only 20 tokens, we simply use the first 20 rows of the positional encoding matrix.

{{< katex displayMode=true >}}
\underbrace{E}_{20\times512}
+
\underbrace{P_{0:20}}_{20\times512}
=
\underbrace{X}_{20\times512}
{{< /katex >}}

The same model can therefore handle sequences of different lengths without changing its positional encoding parameters.

## Are Positional Encodings Trainable?

Sinusoidal positional encodings are deterministic. Every value is calculated using the sine and cosine formulas.

There is nothing to learn in the positional encoding matrix itself.

{{< katex displayMode=true >}}
P_{\text{trainable}}^{\text{sinusoidal}}=0
{{< /katex >}}

This should not be confused with learned positional embeddings, where we maintain a trainable embedding vector for each possible position.

For learned positional embeddings:

{{< katex displayMode=true >}}
P_{\text{trainable}}^{\text{learned}}
=
T_{\max}d_{\text{model}}
{{< /katex >}}

For the configuration discussed above, learned positional embeddings would introduce 131,072 parameters, while sinusoidal encoding introduces none.

## Properties and Limitations

Sinusoidal positional encoding provides a fixed, bounded representation of position.

Since we are using sine and cosine:

{{< katex displayMode=true >}}
-1\leq PE(j,r)\leq1
{{< /katex >}}

There is also a useful property of the norm of each positional vector.

Each sine-cosine pair contributes exactly one to the squared norm.

{{< katex displayMode=true >}}
\sin^2(j\omega_i)+\cos^2(j\omega_i)=1
{{< /katex >}}

For an even model dimension:

{{< katex displayMode=true >}}
\begin{aligned}
\|p_j\|_2^2&=\frac{d_{\text{model}}}{2}\\[8pt]
\|p_j\|_2&=\sqrt{\frac{d_{\text{model}}}{2}}
\end{aligned}
{{< /katex >}}

For a 512-dimensional positional encoding:

{{< katex displayMode=true >}}
\|p_j\|_2=\sqrt{256}=16
{{< /katex >}}

All positions have positional vectors of the same magnitude.

The encoding can also be evaluated for positions beyond those encountered during training, since it is generated from a mathematical function rather than retrieved from a learned lookup table.

This does not, however, guarantee that a trained Transformer will perform well on arbitrarily long sequences. Being able to generate a positional representation and being able to generalize to longer contexts are two different things.

## Formula Reference

### Positional Encoding

{{< katex displayMode=true >}}
\begin{aligned}
PE(j,2i)
&=\sin\left(\frac{j}{10000^{2i/d_{\text{model}}}}\right)
\\[12pt]
PE(j,2i+1)
&=\cos\left(\frac{j}{10000^{2i/d_{\text{model}}}}\right)
\end{aligned}
{{< /katex >}}

### Angular Frequency and Wavelength

{{< katex displayMode=true >}}
\begin{aligned}
\omega_i&=10000^{-2i/d_{\text{model}}}\\[8pt]
\lambda_i&=2\pi\cdot10000^{2i/d_{\text{model}}}
\end{aligned}
{{< /katex >}}

### Combining Token and Positional Representations

{{< katex displayMode=true >}}
X=E+P
{{< /katex >}}

### Squared Euclidean Distance

{{< katex displayMode=true >}}
\|p_a-p_b\|_2^2
=
2\sum_{i=0}^{d_{\text{model}}/2-1}
[1-\cos((a-b)\omega_i)]
{{< /katex >}}

### Dot Product

{{< katex displayMode=true >}}
p_a^\top p_b
=
\sum_{i=0}^{d_{\text{model}}/2-1}
\cos((a-b)\omega_i)
{{< /katex >}}

### Norm of a Positional Encoding

{{< katex displayMode=true >}}
\|p_j\|_2=\sqrt{\frac{d_{\text{model}}}{2}}
{{< /katex >}}

### Trainable Parameters

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{sinusoidal}}&=0\\[8pt]
P_{\text{learned}}&=T_{\max}d_{\text{model}}
\end{aligned}
{{< /katex >}}
