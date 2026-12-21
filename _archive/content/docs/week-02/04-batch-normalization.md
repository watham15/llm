---
title: "L8 — Batch Normalization and Residual Connections"
weight: 40
---

# Batch Normalization and Residual Connections

We have now looked at most of the individual components that make up the Transformer. What remains is understanding how these components are put together in a way that makes the entire network trainable.

There are two problems that become particularly important as neural networks get deeper.

The first is ensuring that gradients can successfully propagate through the network. The second is maintaining reasonably stable activation distributions during training.

These are addressed through residual connections and normalization.

## How Deep Is a Transformer?

The original Transformer contains six encoder layers and six decoder layers.

At first, twelve layers might not sound particularly deep. However, each of these layers contains several internal operations.

For a rough comparison with conventional neural networks, we can count the attention mechanisms and the individual linear transformations of the feed-forward networks as separate processing layers.

An encoder layer consists of:

- One multi-head attention mechanism.
- Two linear layers in the feed-forward network.

A decoder layer consists of:

- One masked multi-head self-attention mechanism.
- One multi-head cross-attention mechanism.
- Two linear layers in the feed-forward network.

This gives us the following rough count:

{{< katex displayMode=true >}}
\begin{aligned}
L_{\text{encoder}}&=6\times3=18\\[8pt]
L_{\text{decoder}}&=6\times4=24\\[8pt]
L_{\text{total}}&=18+24=42
\end{aligned}
{{< /katex >}}

This is not the conventional way of reporting Transformer depth. An architecture with six encoder blocks and six decoder blocks is still described as such. The calculation simply illustrates how many transformations information may have to pass through.

The same problems encountered when training deep convolutional networks and feed-forward networks can therefore arise here as well.

## The Vanishing Gradient Problem

During backpropagation, we calculate how a change in a parameter affects the final loss.

For a network containing several transformations:

{{< katex displayMode=true >}}
h_l=f_l(h_{l-1})
{{< /katex >}}

The gradient of the loss with respect to an earlier representation is obtained using the chain rule.

{{< katex displayMode=true >}}
\frac{\partial\mathcal L}{\partial h_0}
=
\frac{\partial\mathcal L}{\partial h_L}
\frac{\partial h_L}{\partial h_{L-1}}
\cdots
\frac{\partial h_1}{\partial h_0}
{{< /katex >}}

The gradient has to pass through a sequence of derivatives.

Suppose, for simplicity, that each derivative is a scalar equal to 0.5.

For ten transformations:

{{< katex displayMode=true >}}
\prod_{l=1}^{10}0.5
=
0.5^{10}
\approx0.0009766
{{< /katex >}}

For 42 transformations:

{{< katex displayMode=true >}}
0.5^{42}
\approx2.27\times10^{-13}
{{< /katex >}}

The gradient reaching the earlier layers becomes extremely small.

Since gradient-based optimizers update parameters using gradients, very small gradients can make it difficult for earlier layers to learn.

The opposite problem occurs if gradients are repeatedly multiplied by sufficiently large factors. This is known as the exploding gradient problem.

Real neural networks involve Jacobian matrices rather than a sequence of identical scalar derivatives, but this example captures the underlying intuition.

## Residual Connections

The idea of residual connections was popularized by ResNet architectures.

Rather than asking a layer to completely replace its input representation, we allow it to learn a modification to that representation.

Consider an ordinary transformation:

{{< katex displayMode=true >}}
y=F(x)
{{< /katex >}}

A residual connection changes it to:

{{< katex displayMode=true >}}
\boxed{y=x+F(x)}
{{< /katex >}}

The original input is added back to the transformed output.

This gives the network the option of preserving information that was already present in the input while learning additional features.

If the required transformation happens to be close to the identity function, the residual branch only needs to learn:

{{< katex displayMode=true >}}
F(x)\approx0
{{< /katex >}}

Which naturally gives:

{{< katex displayMode=true >}}
y\approx x
{{< /katex >}}

The network does not need to learn the entire identity mapping from scratch.

## How Residual Connections Help Gradients

Consider the residual operation:

{{< katex displayMode=true >}}
y=x+F(x)
{{< /katex >}}

Differentiating with respect to x:

{{< katex displayMode=true >}}
\frac{\partial y}{\partial x}
=
I+J_F(x)
{{< /katex >}}

Here, I is the identity matrix and the Jacobian of F describes how its output changes with respect to its input.

Using the chain rule:

{{< katex displayMode=true >}}
\begin{aligned}
\nabla_x\mathcal L
&=
(I+J_F(x))^\top\nabla_y\mathcal L
\\[12pt]
&=
\nabla_y\mathcal L+
J_F(x)^\top\nabla_y\mathcal L
\end{aligned}
{{< /katex >}}

There is a contribution to the gradient that does not require multiplication by the Jacobian of the residual transformation.

In simpler terms, the gradient now has a more direct path through the network.

Residual connections do not guarantee that gradients will never vanish or explode. Other transformations, including normalization layers, still affect gradient propagation. They nevertheless make deep networks considerably easier to optimize.

## A Numerical Example

Suppose an attention sublayer receives the following token representation:

{{< katex displayMode=true >}}
x=
\begin{bmatrix}
1\\
2\\
3
\end{bmatrix}
{{< /katex >}}

And the attention operation produces:

{{< katex displayMode=true >}}
F(x)=
\begin{bmatrix}
0.5\\
-0.2\\
0.8
\end{bmatrix}
{{< /katex >}}

Without a residual connection, the next sublayer receives F(x).

With a residual connection:

{{< katex displayMode=true >}}
\begin{aligned}
y&=x+F(x)\\[10pt]
&=
\begin{bmatrix}
1\\2\\3
\end{bmatrix}
+
\begin{bmatrix}
0.5\\-0.2\\0.8
\end{bmatrix}
\\[12pt]
&=
\begin{bmatrix}
1.5\\1.8\\3.8
\end{bmatrix}
\end{aligned}
{{< /katex >}}

The resulting representation combines the original features with the newly obtained features.

This is particularly useful in Transformers because an attention operation may gather information from other tokens, while the residual connection retains a direct contribution from the token's original representation.

## Residual Connections in Transformers

Residual connections are placed around each major sublayer of the Transformer.

For an encoder, these are:

{{< katex displayMode=true >}}
\begin{aligned}
H_1&=X+\operatorname{MHA}(X)\\[10pt]
H_2&=H_1+\operatorname{FFN}(H_1)
\end{aligned}
{{< /katex >}}

For a decoder:

{{< katex displayMode=true >}}
\begin{aligned}
H_1&=X+\operatorname{MaskedMHA}(X)\\[10pt]
H_2&=H_1+\operatorname{CrossMHA}(H_1,E)\\[10pt]
H_3&=H_2+\operatorname{FFN}(H_2)
\end{aligned}
{{< /katex >}}

Normalization and dropout have been omitted from these equations for now.

One consequence of using residual connections is that the input and output of each sublayer must have compatible dimensions.

{{< katex displayMode=true >}}
x,F(x)\in\mathbb{R}^{d_{\text{model}}}
{{< /katex >}}

This explains why the feed-forward network expands the model dimension and then projects it back.

{{< katex displayMode=true >}}
512\longrightarrow2048\longrightarrow512
{{< /katex >}}

Without the final projection back to 512 dimensions, we would not be able to directly add the original input to the output.

The same reasoning applies to the output projection in multi-head attention.

## Why Normalize Activations?

Before discussing layer normalization, it is useful to revisit batch normalization.

In conventional machine learning, we often standardize input features before training a model.

For a feature x with mean mu and variance sigma squared:

{{< katex displayMode=true >}}
\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2}}
{{< /katex >}}

This gives the transformed feature a mean of zero and a variance of one, assuming the original variance is nonzero.

Standardization is useful when different features operate on very different numerical scales.

For example, suppose our dataset contains someone's age and annual income.

| Feature | Example value |
|---|---:|
| Age | 25 |
| Annual income | 600,000 |

The values differ by several orders of magnitude.

Standardizing them places their numerical scales on a more comparable footing.

The interesting observation made in the lecture is that the original input is not the only input to a neural network.

Consider the activations of a deep network:

{{< katex displayMode=true >}}
\begin{aligned}
H_1&=f_1(X)\\[8pt]
H_2&=f_2(H_1)\\[8pt]
H_3&=f_3(H_2)
\end{aligned}
{{< /katex >}}

The output H_1 of the first layer becomes the input to the second layer. Likewise, H_2 becomes the input to the third layer.

Even if X has been standardized, there is no guarantee that any of these intermediate activations remain standardized.

The weights and biases of each transformation can change their distributions.

Batch normalization extends the idea of standardizing the input to intermediate activations within the network.

## Batch Normalization

Suppose we pass a mini-batch containing m training samples through a hidden layer with d neurons.

Let:

{{< katex displayMode=true >}}
x_i^{(j,l)}
{{< /katex >}}

denote the activation of neuron i, for training sample j, in layer l.

There are three indices involved here.

| Index | Meaning |
|---|---|
| i | Feature or neuron |
| j | Training sample within the batch |
| l | Network layer |

For now, consider just one layer and omit the layer index.

The activation matrix can be represented as:

{{< katex displayMode=true >}}
X=
\begin{bmatrix}
x_1^{(1)}&x_2^{(1)}&\cdots&x_d^{(1)}\\
x_1^{(2)}&x_2^{(2)}&\cdots&x_d^{(2)}\\
\vdots&\vdots&\ddots&\vdots\\
x_1^{(m)}&x_2^{(m)}&\cdots&x_d^{(m)}
\end{bmatrix}
{{< /katex >}}

The dimensions are:

{{< katex displayMode=true >}}
X\in\mathbb{R}^{m\times d}
{{< /katex >}}

Each row represents one training sample and each column represents the activations of a particular neuron.

Batch normalization operates across the batch dimension.

In the above matrix, we independently normalize each column using statistics obtained from all the samples in the mini-batch.

## The Batch Normalization Equations

### Step 1: Calculate the Mean

For the i-th feature:

{{< katex displayMode=true >}}
\mu_i=\frac{1}{m}\sum_{j=1}^{m}x_i^{(j)}
{{< /katex >}}

Notice that the feature index i remains fixed while the sample index j varies.

We calculate a separate mean for every feature.

### Step 2: Calculate the Variance

{{< katex displayMode=true >}}
\sigma_i^2
=
\frac{1}{m}
\sum_{j=1}^{m}
(x_i^{(j)}-\mu_i)^2
{{< /katex >}}

Again, this is calculated independently for each feature across the entire mini-batch.

### Step 3: Standardize the Activations

{{< katex displayMode=true >}}
\hat{x}_i^{(j)}
=
\frac{x_i^{(j)}-\mu_i}
{\sqrt{\sigma_i^2+\epsilon}}
{{< /katex >}}

Epsilon is a small positive constant that prevents division by zero and improves numerical stability.

Note that we divide by the standard deviation, not the variance.

### Step 4: Scale and Shift

Batch normalization introduces two additional trainable parameters for every feature.

{{< katex displayMode=true >}}
y_i^{(j)}
=
\gamma_i\hat{x}_i^{(j)}+\beta_i
{{< /katex >}}

Gamma controls the scale of the normalized activations, while beta controls their shift.

Combining the normalization and affine transformation:

{{< katex displayMode=true >}}
\boxed{
y_i^{(j)}
=
\gamma_i
\frac{x_i^{(j)}-\mu_i}
{\sqrt{\sigma_i^2+\epsilon}}
+\beta_i
}
{{< /katex >}}

This is the complete batch normalization operation.

## Worked Example

Consider a batch containing three training samples, each having three hidden features.

{{< katex displayMode=true >}}
X=
\begin{bmatrix}
1&2&4\\
3&2&8\\
5&8&12
\end{bmatrix}
{{< /katex >}}

Here:

{{< katex displayMode=true >}}
\begin{aligned}
m&=3\\[8pt]
d&=3
\end{aligned}
{{< /katex >}}

### Calculate the Mean of Each Feature

{{< katex displayMode=true >}}
\begin{aligned}
\mu_1&=\frac{1+3+5}{3}=3\\[10pt]
\mu_2&=\frac{2+2+8}{3}=4\\[10pt]
\mu_3&=\frac{4+8+12}{3}=8
\end{aligned}
{{< /katex >}}

The mean vector is:

{{< katex displayMode=true >}}
\mu=
\begin{bmatrix}
3&4&8
\end{bmatrix}
{{< /katex >}}

### Calculate the Variances

For the first feature:

{{< katex displayMode=true >}}
\begin{aligned}
\sigma_1^2
&=\frac{(1-3)^2+(3-3)^2+(5-3)^2}{3}\\[10pt]
&=\frac{8}{3}
\end{aligned}
{{< /katex >}}

For the second feature:

{{< katex displayMode=true >}}
\begin{aligned}
\sigma_2^2
&=\frac{(2-4)^2+(2-4)^2+(8-4)^2}{3}\\[10pt]
&=8
\end{aligned}
{{< /katex >}}

For the third feature:

{{< katex displayMode=true >}}
\begin{aligned}
\sigma_3^2
&=\frac{(4-8)^2+(8-8)^2+(12-8)^2}{3}\\[10pt]
&=\frac{32}{3}
\end{aligned}
{{< /katex >}}

The variance vector becomes:

{{< katex displayMode=true >}}
\sigma^2=
\begin{bmatrix}
\frac{8}{3}&8&\frac{32}{3}
\end{bmatrix}
{{< /katex >}}

### Normalize the Activations

Ignoring epsilon for this calculation, the first feature of the first sample becomes:

{{< katex displayMode=true >}}
\begin{aligned}
\hat{x}_1^{(1)}
&=\frac{1-3}{\sqrt{8/3}}\\[8pt]
&\approx-1.2247
\end{aligned}
{{< /katex >}}

Repeating the operation for every sample and feature:

{{< katex displayMode=true >}}
\hat{X}\approx
\begin{bmatrix}
-1.2247&-0.7071&-1.2247\\
0&-0.7071&0\\
1.2247&1.4142&1.2247
\end{bmatrix}
{{< /katex >}}

Each column now has approximately zero mean and unit variance.

Notice that we did not normalize across the rows. The statistics of each training sample independently are not what batch normalization is concerned with.

## Why Do We Need Gamma and Beta?

At first glance, forcing every hidden feature to have zero mean and unit variance seems reasonable.

However, what if a network actually needs a particular feature to have a nonzero mean or a larger variance to solve the task?

Standardizing the activations without giving the network any control over their final distribution would unnecessarily restrict the representations it can learn.

Gamma and beta give the network that flexibility.

{{< katex displayMode=true >}}
y=\gamma\hat{x}+\beta
{{< /katex >}}

Suppose:

{{< katex displayMode=true >}}
\begin{aligned}
\gamma&=1\\[8pt]
\beta&=0
\end{aligned}
{{< /katex >}}

Then:

{{< katex displayMode=true >}}
y=\hat{x}
{{< /katex >}}

The normalized values remain unchanged.

If gamma and beta instead take the values:

{{< katex displayMode=true >}}
\begin{aligned}
\gamma&=\sqrt{\sigma^2+\epsilon}\\[8pt]
\beta&=\mu
\end{aligned}
{{< /katex >}}

We obtain:

{{< katex displayMode=true >}}
\begin{aligned}
y
&=\sqrt{\sigma^2+\epsilon}
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\mu\\[12pt]
&=x-\mu+\mu\\[8pt]
&=x
\end{aligned}
{{< /katex >}}

In theory, the original non-normalized representation can be recovered for a particular set of statistics.

One qualification is that gamma and beta are learned parameters shared across batches, while the batch statistics can change from one batch to another. They cannot necessarily undo normalization exactly for every possible mini-batch.

The purpose of this example is to illustrate the flexibility introduced by the affine transformation.

### Mean and Variance After Scaling

Given:

{{< katex displayMode=true >}}
y=\gamma\hat{x}+\beta
{{< /katex >}}

The mean becomes:

{{< katex displayMode=true >}}
\begin{aligned}
\mathbb{E}[y]
&=\gamma\mathbb{E}[\hat{x}]+\beta\\[8pt]
&=\beta
\end{aligned}
{{< /katex >}}

And the variance becomes:

{{< katex displayMode=true >}}
\begin{aligned}
\operatorname{Var}(y)
&=\gamma^2\operatorname{Var}(\hat{x})\\[8pt]
&\approx\gamma^2
\end{aligned}
{{< /katex >}}

The approximation comes from the small epsilon term used in normalization.

Thus, beta controls the mean of the transformed distribution and the magnitude of gamma controls its standard deviation.

## Is Batch Normalization Differentiable?

We cannot arbitrarily insert transformations into a neural network without considering whether gradients can propagate through them.

Fortunately, the batch normalization operations involve differentiable calculations:

- Computing a mean.
- Computing a variance.
- Subtraction.
- Division by a positive square root.
- Multiplication and addition.

Suppose a hidden layer produces:

{{< katex displayMode=true >}}
H=XW+b
{{< /katex >}}

After normalization and affine transformation:

{{< katex displayMode=true >}}
\begin{aligned}
\hat{H}&=\operatorname{Normalize}(H)\\[8pt]
Y&=\gamma\odot\hat{H}+\beta
\end{aligned}
{{< /katex >}}

Backpropagation can pass through Y, the normalization operation and the original linear transformation.

The trainable parameters of the preceding layer, along with gamma and beta, can all be updated using the gradient of the final loss.

The normalization means and variances themselves are computed statistics rather than directly optimized parameters.

One interesting consequence of batch normalization is that the normalized activation of one sample depends on the other samples in its mini-batch.

Its gradients therefore also account for those dependencies.

## Number of Trainable Parameters

For a hidden layer containing d features, batch normalization introduces:

{{< katex displayMode=true >}}
\gamma,\beta\in\mathbb{R}^{d}
{{< /katex >}}

The number of additional trainable parameters is:

{{< katex displayMode=true >}}
\boxed{P_{\text{BN}}=2d}
{{< /katex >}}

For 512 features:

{{< katex displayMode=true >}}
P_{\text{BN}}=2\times512=1024
{{< /katex >}}

There may also be stored running means and variances, but these are not trainable parameters.

## Why Use Mini-Batch Statistics?

When standardizing a conventional dataset, we can calculate the mean and variance of each feature using the entire training dataset.

This is not practical for intermediate neural network activations.

The activations depend on the current weights of the model. Those weights are constantly changing as training progresses.

To compute exact activation statistics across the entire training dataset at every optimization step, we would repeatedly have to pass all training samples through the current network.

Instead, batch normalization estimates these statistics using the samples currently present in the mini-batch.

This is also where the name *batch normalization* comes from.

## Batch Normalization During Training and Inference

*Additional implementation detail.*

During training, batch normalization typically uses the current mini-batch statistics.

{{< katex displayMode=true >}}
\mu_{\mathcal B},\sigma_{\mathcal B}^2
{{< /katex >}}

It also maintains running estimates of the activation means and variances.

An exponential moving average can be expressed as:

{{< katex displayMode=true >}}
\begin{aligned}
\mu_{\text{running}}
&\leftarrow
(1-\rho)\mu_{\text{running}}
+\rho\mu_{\mathcal B}
\\[12pt]
\sigma_{\text{running}}^2
&\leftarrow
(1-\rho)\sigma_{\text{running}}^2
+\rho\sigma_{\mathcal B}^2
\end{aligned}
{{< /katex >}}

The exact treatment of variance estimators and momentum depends on the implementation.

During inference, the stored running statistics are normally used rather than statistics from the current inference batch.

{{< katex displayMode=true >}}
y_i=
\gamma_i
\frac{x_i-\mu_{\text{running},i}}
{\sqrt{\sigma_{\text{running},i}^2+\epsilon}}
+\beta_i
{{< /katex >}}

This ensures that predictions do not unnecessarily depend on which other samples happen to be processed in the same inference batch.

## Limitations of Batch Normalization

Batch normalization works very well in many architectures, particularly convolutional neural networks.

However, its dependence on batch statistics introduces some difficulties.

### Small Batch Sizes

The mean and variance calculated from a small number of samples may be poor estimates of the actual activation distribution.

This can introduce considerable variation between training batches.

### Batch Size of One

Consider the simple case in which batch normalization calculates statistics across the sample dimension alone, and the batch contains one sample.

Then:

{{< katex displayMode=true >}}
\begin{aligned}
\mu_i&=x_i^{(1)}\\[8pt]
\sigma_i^2&=0
\end{aligned}
{{< /katex >}}

The normalized activation becomes:

{{< katex displayMode=true >}}
\begin{aligned}
\hat{x}_i^{(1)}
&=
\frac{x_i^{(1)}-x_i^{(1)}}{\sqrt{\epsilon}}\\[8pt]
&=0
\end{aligned}
{{< /katex >}}

After scaling and shifting:

{{< katex displayMode=true >}}
y_i^{(1)}=\beta_i
{{< /katex >}}

The original sample-dependent activation is lost.

This illustrates why batch normalization across samples alone is unsuitable when there is only one value available per feature for estimating statistics.

Some variants of batch normalization also aggregate over spatial or temporal dimensions, so a batch size of one is not universally impossible.

### Variable-Length Sequences

Unlike ordinary tabular data, Transformer inputs contain sequences of tokens with varying lengths.

A batch of sentences may contain substantial amounts of padding.

If normalization statistics are calculated across token positions without accounting for padding, these artificial tokens can distort the statistics.

### Dependency Between Samples

A batch-normalized representation can depend on the other samples present in the batch during training.

For Transformer architectures, it is often more convenient for the normalization of a token representation to be independent of other sequences.

The lecture also mentions PowerNorm, a modified normalization technique proposed after studying the limitations of ordinary batch normalization in Transformers.

The original Transformer instead uses a simpler alternative known as layer normalization.

## Batch Normalization and Layer Normalization

The fundamental difference between the two methods lies in which dimension we use to calculate the mean and variance.

Consider an activation matrix of shape:

{{< katex displayMode=true >}}
X\in\mathbb{R}^{m\times d}
{{< /katex >}}

Batch normalization operates across the m training samples for each feature.

Layer normalization operates across the d features of each individual sample.

| Property | Batch Normalization | Layer Normalization |
|---|---|---|
| Statistics calculated across | Batch dimension | Feature dimension |
| Depends on other samples | Yes, during training | No |
| Suitable for a single sample | Inference or other aggregation axes | Yes |
| Running statistics required | Usually | No |
| Common applications | CNNs | Transformers |

In the context of Transformers, each token's hidden representation has its own feature dimension.

Layer normalization allows us to normalize that representation without depending on other tokens or examples in the batch.

We will work through its mathematical formulation in Lecture 10.
