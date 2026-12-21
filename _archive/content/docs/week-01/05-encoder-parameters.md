---
title: "Counting Encoder Parameters"
weight: 50
---

# Counting Encoder Parameters

Now that we have looked at the individual components of a Transformer encoder, we can calculate how many trainable parameters it contains.

The calculation is fairly straightforward once we know the dimensions of the weight matrices involved. Most of it comes down to counting the number of elements in linear layers.

We will use the configuration of the original Transformer base model.

| Hyperparameter | Value |
|---|---:|
| Model dimension | 512 |
| Number of attention heads | 8 |
| Query dimension per head | 64 |
| Key dimension per head | 64 |
| Value dimension per head | 64 |
| Feed-forward intermediate dimension | 2048 |
| Number of encoder layers | 6 |

## What Counts as a Parameter?

Consider a simple linear transformation:

{{< katex displayMode=true >}}
y=xW+b
{{< /katex >}}

If the input has dimension \(d_{\text{in}}\) and the output has dimension \(d_{\text{out}}\), the weight matrix and bias vector have dimensions:

{{< katex displayMode=true >}}
\begin{aligned}
W&\in\mathbb{R}^{d_{\text{in}}\times d_{\text{out}}}\\[8pt]
b&\in\mathbb{R}^{d_{\text{out}}}
\end{aligned}
{{< /katex >}}

The total number of trainable parameters is therefore:

{{< katex displayMode=true >}}
\boxed{
P=d_{\text{in}}d_{\text{out}}+d_{\text{out}}
}
{{< /katex >}}

The first term corresponds to the weights and the second corresponds to the biases.

If the question specifically asks for weights only, the bias term should be excluded.

For example, a linear layer mapping 512 input features to 64 output features contains:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{weights}}&=512\times64\\[8pt]
&=32,768\\[12pt]
P_{\text{bias}}&=64\\[12pt]
P_{\text{total}}&=32,832
\end{aligned}
{{< /katex >}}

The number of times this layer is applied does not affect its parameter count. Whether we pass one token or a thousand tokens through it, the same weights are used.

## Counting Multi-Head Attention Parameters

A multi-head attention layer contains four types of trainable projection matrices:

- Query projection
- Key projection
- Value projection
- Output projection

We will initially follow the counting convention used in the lecture handout, which counts the attention projection weights but excludes their biases.

### Dimension of Each Head

The embedding dimension is divided equally among the eight attention heads.

{{< katex displayMode=true >}}
\begin{aligned}
d_k=d_v
&=\frac{d_{\text{model}}}{H}\\[8pt]
&=\frac{512}{8}\\[8pt]
&=64
\end{aligned}
{{< /katex >}}

Each head receives a 512-dimensional input representation and projects it into a 64-dimensional space.

### Query Projection

For a single head, the query projection matrix is:

{{< katex displayMode=true >}}
W_Q^{(i)}\in\mathbb{R}^{512\times64}
{{< /katex >}}

The number of weights in a single query projection is:

{{< katex displayMode=true >}}
\begin{aligned}
P_{Q,\text{head}}&=512\times64\\[8pt]
&=32,768
\end{aligned}
{{< /katex >}}

Since we have eight attention heads:

{{< katex displayMode=true >}}
\begin{aligned}
P_{Q,\text{total}}&=8\times32,768\\[8pt]
&=262,144
\end{aligned}
{{< /katex >}}

### Key Projection

The key projection has the same dimensions as the query projection.

{{< katex displayMode=true >}}
W_K^{(i)}\in\mathbb{R}^{512\times64}
{{< /katex >}}

For all eight heads:

{{< katex displayMode=true >}}
\begin{aligned}
P_{K,\text{total}}&=8\times512\times64\\[8pt]
&=262,144
\end{aligned}
{{< /katex >}}

### Value Projection

In the original Transformer, the value dimension is also 64.

{{< katex displayMode=true >}}
W_V^{(i)}\in\mathbb{R}^{512\times64}
{{< /katex >}}

The parameter count is consequently identical.

{{< katex displayMode=true >}}
\begin{aligned}
P_{V,\text{total}}&=8\times512\times64\\[8pt]
&=262,144
\end{aligned}
{{< /katex >}}

### Total Query, Key and Value Parameters

Adding the three projections:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{QKV}}&=P_Q+P_K+P_V\\[8pt]
&=262,144+262,144+262,144\\[8pt]
&=786,432
\end{aligned}
{{< /katex >}}

At this point, we have counted the projection weights from all attention heads.

We still need to account for the output projection that combines their representations.

### Output Projection

Each of the eight heads produces a 64-dimensional representation.

After concatenation:

{{< katex displayMode=true >}}
8\times64=512
{{< /katex >}}

The output projection maps this concatenated representation back to the model dimension.

{{< katex displayMode=true >}}
W_O\in\mathbb{R}^{512\times512}
{{< /katex >}}

The corresponding number of weights is:

{{< katex displayMode=true >}}
\begin{aligned}
P_O&=512\times512\\[8pt]
&=262,144
\end{aligned}
{{< /katex >}}

### Total Multi-Head Attention Weights

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{MHA}}
&=P_Q+P_K+P_V+P_O\\[8pt]
&=786,432+262,144\\[8pt]
&=\boxed{1,048,576}
\end{aligned}
{{< /katex >}}

| Projection | Weights per head | Total weights |
|---|---:|---:|
| Query | 32,768 | 262,144 |
| Key | 32,768 | 262,144 |
| Value | 32,768 | 262,144 |
| Output | — | 262,144 |
| **Total** | | **1,048,576** |

The output projection is shared across the combined representation of all heads. We do not introduce a separate output projection of dimension 512 × 512 for every head.

## A General Formula for Attention Parameters

We do not really need to calculate each head individually every time we encounter a parameter-counting question.

Recall that:

{{< katex displayMode=true >}}
d_k=d_v=\frac{d_{\text{model}}}{H}
{{< /katex >}}

The total number of query projection weights is:

{{< katex displayMode=true >}}
\begin{aligned}
P_Q
&=H\times d_{\text{model}}\times d_k\\[8pt]
&=H\times d_{\text{model}}
\times\frac{d_{\text{model}}}{H}\\[8pt]
&=d_{\text{model}}^2
\end{aligned}
{{< /katex >}}

The same result holds for the key and value projections.

The output projection also has a parameter count equal to the square of the model dimension.

Therefore:

{{< katex displayMode=true >}}
\boxed{
P_{\text{MHA,weights}}=4d_{\text{model}}^2
}
{{< /katex >}}

For the configuration used in the lecture:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{MHA,weights}}
&=4\times512^2\\[8pt]
&=1,048,576
\end{aligned}
{{< /katex >}}

This formula assumes standard multi-head attention where the combined query, key and value dimensions are each equal to the model dimension.

### Including the Biases

If biases are included in all four projections, we need to account for them separately.

For each individual head, the query projection has 64 bias parameters. Across all eight heads:

{{< katex displayMode=true >}}
P_{b_Q}=8\times64=512
{{< /katex >}}

Similarly:

{{< katex displayMode=true >}}
\begin{aligned}
P_{b_K}&=512\\[8pt]
P_{b_V}&=512\\[8pt]
P_{b_O}&=512
\end{aligned}
{{< /katex >}}

The total number of bias parameters becomes:

{{< katex displayMode=true >}}
P_{\text{bias}}=4d_{\text{model}}
{{< /katex >}}

Hence, the complete multi-head attention parameter count, including biases, is:

{{< katex displayMode=true >}}
\boxed{
P_{\text{MHA}}=4d_{\text{model}}^2+4d_{\text{model}}
}
{{< /katex >}}

For a model dimension of 512:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{MHA}}
&=4(512)^2+4(512)\\[8pt]
&=1,048,576+2,048\\[8pt]
&=1,050,624
\end{aligned}
{{< /katex >}}

## Counting Feed-Forward Network Parameters

The position-wise feed-forward network consists of two linear layers.

The first expands the model dimension from 512 to 2048, and the second projects the representation back to 512.

{{< katex displayMode=true >}}
512\longrightarrow2048\longrightarrow512
{{< /katex >}}

The feed-forward operation is:

{{< katex displayMode=true >}}
\operatorname{FFN}(x)
=
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
{{< /katex >}}

### First Linear Layer

The weight matrix has dimensions:

{{< katex displayMode=true >}}
W_1\in\mathbb{R}^{512\times2048}
{{< /katex >}}

The bias vector has 2048 elements.

{{< katex displayMode=true >}}
\begin{aligned}
P_{W_1}&=512\times2048\\[8pt]
&=1,048,576\\[12pt]
P_{b_1}&=2048
\end{aligned}
{{< /katex >}}

Adding the weights and biases:

{{< katex displayMode=true >}}
P_{\text{Linear}_1}=1,050,624
{{< /katex >}}

### Second Linear Layer

The second layer projects the 2048-dimensional intermediate representation back to the model dimension of 512.

{{< katex displayMode=true >}}
W_2\in\mathbb{R}^{2048\times512}
{{< /katex >}}

Its weight and bias counts are:

{{< katex displayMode=true >}}
\begin{aligned}
P_{W_2}&=2048\times512\\[8pt]
&=1,048,576\\[12pt]
P_{b_2}&=512
\end{aligned}
{{< /katex >}}

Therefore:

{{< katex displayMode=true >}}
P_{\text{Linear}_2}=1,049,088
{{< /katex >}}

### Total Feed-Forward Network Parameters

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{FFN}}
&=P_{\text{Linear}_1}+P_{\text{Linear}_2}\\[8pt]
&=1,050,624+1,049,088\\[8pt]
&=\boxed{2,099,712}
\end{aligned}
{{< /katex >}}

| Component | Weights | Biases |
|---|---:|---:|
| First linear layer | 1,048,576 | 2,048 |
| Second linear layer | 1,048,576 | 512 |
| **Total** | **2,097,152** | **2,560** |

Notice that the feed-forward network contains roughly twice as many weights as the entire multi-head attention mechanism in this configuration.

Despite attention receiving most of the discussion when introducing Transformers, the feed-forward network accounts for a considerable portion of the model's parameters.

## General Formula for Feed-Forward Parameters

For a model dimension of \(d_{\text{model}}\) and an intermediate dimension of \(d_{\text{ff}}\):

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{Linear}_1}
&=d_{\text{model}}d_{\text{ff}}+d_{\text{ff}}
\\[10pt]
P_{\text{Linear}_2}
&=d_{\text{ff}}d_{\text{model}}+d_{\text{model}}
\end{aligned}
{{< /katex >}}

Adding both expressions:

{{< katex displayMode=true >}}
\boxed{
P_{\text{FFN}}
=2d_{\text{model}}d_{\text{ff}}
+d_{\text{ff}}+d_{\text{model}}
}
{{< /katex >}}

If we are only counting weights:

{{< katex displayMode=true >}}
P_{\text{FFN,weights}}
=2d_{\text{model}}d_{\text{ff}}
{{< /katex >}}

Since the original Transformer uses an intermediate dimension four times larger than the model dimension:

{{< katex displayMode=true >}}
d_{\text{ff}}=4d_{\text{model}}
{{< /katex >}}

Substituting this into the weight count:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{FFN,weights}}
&=2d_{\text{model}}(4d_{\text{model}})\\[8pt]
&=8d_{\text{model}}^2
\end{aligned}
{{< /katex >}}

Compare this with multi-head attention:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{MHA,weights}}&=4d_{\text{model}}^2\\[8pt]
P_{\text{FFN,weights}}&=8d_{\text{model}}^2
\end{aligned}
{{< /katex >}}

Ignoring biases and normalization parameters, one-third of the encoder layer weights belong to attention and two-thirds belong to the feed-forward network.

## Total Parameters in One Encoder Layer

Following the counting convention used in the lecture handout, we include the attention projection weights and the feed-forward weights and biases.

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{encoder}}
&=P_{\text{MHA}}+P_{\text{FFN}}\\[8pt]
&=1,048,576+2,099,712\\[8pt]
&=\boxed{3,148,288}
\end{aligned}
{{< /katex >}}

This gives us approximately 3.15 million parameters in one encoder layer.

| Component | Parameters |
|---|---:|
| Query projection | 262,144 |
| Key projection | 262,144 |
| Value projection | 262,144 |
| Output projection | 262,144 |
| First FFN layer, including bias | 1,050,624 |
| Second FFN layer, including bias | 1,049,088 |
| **Total** | **3,148,288** |

The corresponding general formula under this convention is:

{{< katex displayMode=true >}}
\boxed{
P_{\text{encoder}}
=4d_{\text{model}}^2
+2d_{\text{model}}d_{\text{ff}}
+d_{\text{ff}}+d_{\text{model}}
}
{{< /katex >}}

## Parameters Across Six Encoder Layers

The original Transformer has six encoder layers, each with its own set of trainable weight matrices.

The weights are not shared across the layers.

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{encoder stack}}
&=6\times3,148,288\\[8pt]
&=18,889,728\\[8pt]
&\approx18.89\text{ million}
\end{aligned}
{{< /katex >}}

This count corresponds to the encoder stack under the lecture's counting convention. It does not include token embeddings, decoder layers or the language modelling head.

## Additional Parameters: Layer Normalization

The lecture's calculation leaves out layer normalization parameters. For completeness, let us include them as well.

Recall the layer normalization equation:

{{< katex displayMode=true >}}
\operatorname{LayerNorm}(x)=
\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\beta
{{< /katex >}}

The scale and shift vectors are trainable.

{{< katex displayMode=true >}}
\gamma,\beta\in\mathbb{R}^{d_{\text{model}}}
{{< /katex >}}

This gives us:

{{< katex displayMode=true >}}
P_{\text{LayerNorm}}=2d_{\text{model}}
{{< /katex >}}

For a model dimension of 512:

{{< katex displayMode=true >}}
P_{\text{LayerNorm}}=2\times512=1024
{{< /katex >}}

There are two layer normalization operations in a standard original Transformer encoder layer, one associated with attention and the other with the feed-forward network.

{{< katex displayMode=true >}}
P_{\text{LN,total}}=2\times1024=2048
{{< /katex >}}

The mean and variance are calculated from the input activations and are not trainable parameters.

## Complete Encoder Parameter Count

If we include:

- All four attention projection weights and biases
- Both feed-forward weight matrices and biases
- Both affine layer normalization operations

Then a more complete count becomes:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{encoder}}
&=P_{\text{MHA}}+P_{\text{FFN}}+P_{\text{LN}}\\[8pt]
&=1,050,624+2,099,712+2,048\\[8pt]
&=\boxed{3,152,384}
\end{aligned}
{{< /katex >}}

Across six encoder layers:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{encoder stack}}
&=6\times3,152,384\\[8pt]
&=18,914,304\\[8pt]
&\approx18.91\text{ million}
\end{aligned}
{{< /katex >}}

The difference between this value and the lecture's value comes from the attention biases and layer normalization parameters that were excluded earlier.

The general formula for this more complete encoder layer is:

{{< katex displayMode=true >}}
\boxed{
P_{\text{encoder}}
=
4d_{\text{model}}^2
+2d_{\text{model}}d_{\text{ff}}
+d_{\text{ff}}+9d_{\text{model}}
}
{{< /katex >}}

| Counting convention | Single layer | Six layers |
|---|---:|---:|
| Weights only | 3,145,728 | 18,874,368 |
| Lecture handout | 3,148,288 | 18,889,728 |
| All projection biases and affine layer norms | 3,152,384 | 18,914,304 |

The appropriate answer depends on which components the question asks us to account for.

## Verifying the Parameters With PyTorch

We can verify the complete encoder layer parameter count using PyTorch.

```python
from torch import nn

encoder_layer = nn.TransformerEncoderLayer(
    d_model=512,
    nhead=8,
    dim_feedforward=2048,
    activation="relu",
    batch_first=True
)

total = sum(
    p.numel()
    for p in encoder_layer.parameters()
    if p.requires_grad
)

print(total)
```

Output:

```text
3152384
```

To see where these parameters come from:

```python
for name, param in encoder_layer.named_parameters():
    print(name, param.shape, param.numel())
```

The parameter counts should be:

| Parameter | Shape | Count |
|---|---|---:|
| in_proj_weight | 1536 × 512 | 786,432 |
| in_proj_bias | 1536 | 1,536 |
| out_proj.weight | 512 × 512 | 262,144 |
| out_proj.bias | 512 | 512 |
| linear1.weight | 2048 × 512 | 1,048,576 |
| linear1.bias | 2048 | 2,048 |
| linear2.weight | 512 × 2048 | 1,048,576 |
| linear2.bias | 512 | 512 |
| norm1.weight | 512 | 512 |
| norm1.bias | 512 | 512 |
| norm2.weight | 512 | 512 |
| norm2.bias | 512 | 512 |

PyTorch combines the query, key and value projection weights into a single matrix named `in_proj_weight`.

Instead of storing three separate 512 × 512 matrices, it stores a matrix of dimension:

{{< katex displayMode=true >}}
(3\times512)\times512=1536\times512
{{< /katex >}}

The total number of parameters remains unchanged.

## Parameters Outside the Encoder Stack

Counting the encoder layers alone does not give us the total parameter count of an entire Transformer model.

Other components can contribute a substantial number of parameters.

### Token Embeddings

Suppose the vocabulary contains \(V\) tokens and each token is represented by an embedding of dimension \(d_{\text{model}}\).

The embedding matrix has dimensions:

{{< katex displayMode=true >}}
E\in\mathbb{R}^{V\times d_{\text{model}}}
{{< /katex >}}

The parameter count is:

{{< katex displayMode=true >}}
\boxed{
P_{\text{embedding}}=Vd_{\text{model}}
}
{{< /katex >}}

For a vocabulary size of 30,000 and an embedding dimension of 512:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{embedding}}
&=30,000\times512\\[8pt]
&=15,360,000
\end{aligned}
{{< /katex >}}

That is 15.36 million parameters from the embedding layer alone.

### Learned Positional Embeddings

If a model uses learned positional embeddings, their parameter count depends on the maximum supported sequence length.

{{< katex displayMode=true >}}
P_{\text{positional}}=
L_{\max}d_{\text{model}}
{{< /katex >}}

For a maximum sequence length of 1024:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{positional}}
&=1024\times512\\[8pt]
&=524,288
\end{aligned}
{{< /katex >}}

Fixed sinusoidal positional encodings, as used in the original Transformer, contain no trainable parameters.

### Language Modelling Head

A language modelling head maps the final hidden representation to a score for each token in the vocabulary.

{{< katex displayMode=true >}}
W_{\text{LM}}\in
\mathbb{R}^{d_{\text{model}}\times V}
{{< /katex >}}

Including a bias vector, its parameter count is:

{{< katex displayMode=true >}}
P_{\text{LM}}=d_{\text{model}}V+V
{{< /katex >}}

Some language models share the output projection weights with the token embedding matrix. This is known as weight tying.

When weights are tied, the shared matrix should only be counted once.

## How Hyperparameters Affect Parameter Count

Different architectural hyperparameters affect the model size in different ways.

### Model Dimension

The attention weight count grows quadratically with the model dimension.

{{< katex displayMode=true >}}
P_{\text{MHA}}=4d_{\text{model}}^2
{{< /katex >}}

If the model dimension is doubled:

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{MHA}}'
&=4(2d_{\text{model}})^2\\[8pt]
&=16d_{\text{model}}^2\\[8pt]
&=4P_{\text{MHA}}
\end{aligned}
{{< /katex >}}

Doubling the model dimension quadruples the attention weights.

If the feed-forward dimension is also scaled proportionally, the feed-forward weights grow quadratically as well.

### Number of Attention Heads

Keeping the model dimension fixed:

{{< katex displayMode=true >}}
d_k=\frac{d_{\text{model}}}{H}
{{< /katex >}}

Increasing the number of heads reduces the dimension of each head.

For standard multi-head attention, the total projection parameter count remains unchanged.

### Feed-Forward Dimension

The feed-forward parameter count grows approximately linearly with the intermediate dimension when the model dimension is fixed.

{{< katex displayMode=true >}}
P_{\text{FFN,weights}}
=2d_{\text{model}}d_{\text{ff}}
{{< /katex >}}

Doubling the feed-forward dimension doubles the feed-forward weights.

### Number of Layers

If each layer contains an identical number of parameters but uses independent weight matrices:

{{< katex displayMode=true >}}
P_{\text{stack}}=NP_{\text{layer}}
{{< /katex >}}

Doubling the number of layers doubles the parameters in the stack.

### Sequence Length

Increasing the sequence length does not increase the number of trainable weights in the encoder layers.

It does, however, increase the size of the attention matrices.

{{< katex displayMode=true >}}
A\in\mathbb{R}^{T\times T}
{{< /katex >}}

Doubling the sequence length quadruples the number of attention scores.

This is a distinction between model size and computational cost. A model can require much more computation without having any additional trainable parameters.

The exception is when we increase the capacity of a learned positional embedding table, which would introduce additional parameters.

| Hyperparameter | Effect on parameters |
|---|---|
| Model dimension | Quadratic for standard attention |
| Number of heads | Unchanged if model dimension is fixed |
| Feed-forward dimension | Linear if model dimension is fixed |
| Number of layers | Linear |
| Vocabulary size | Linear for embeddings |
| Input sequence length | No change to encoder layer parameters |
| Maximum learned position count | Linear |

## Worked Example

Consider a Transformer encoder layer with the following configuration:

| Quantity | Value |
|---|---:|
| Model dimension | 1024 |
| Attention heads | 16 |
| Feed-forward dimension | 4096 |

Calculate the total parameter count, including the attention biases, feed-forward biases and layer normalization parameters.

### Attention Head Dimension

{{< katex displayMode=true >}}
d_k=\frac{1024}{16}=64
{{< /katex >}}

### Multi-Head Attention

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{MHA}}
&=4(1024)^2+4(1024)\\[8pt]
&=4,194,304+4096\\[8pt]
&=4,198,400
\end{aligned}
{{< /katex >}}

### Feed-Forward Network

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{FFN}}
&=2(1024)(4096)+4096+1024\\[8pt]
&=8,388,608+5120\\[8pt]
&=8,393,728
\end{aligned}
{{< /katex >}}

### Layer Normalization

{{< katex displayMode=true >}}
P_{\text{LN}}=4(1024)=4096
{{< /katex >}}

### Total

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{encoder}}
&=4,198,400+8,393,728+4096\\[8pt]
&=12,596,224\\[8pt]
&\approx\boxed{12.6\text{ million}}
\end{aligned}
{{< /katex >}}

If the question only asks for self-attention parameters, including weights and biases, the answer would instead be approximately 4.2 million.

## Formula Reference

The following formulas assume standard multi-head attention, a two-layer feed-forward network and two affine layer normalization operations per encoder layer.

| Symbol | Meaning |
|---|---|
| d | Model dimension |
| f | Feed-forward intermediate dimension |
| H | Number of attention heads |
| N | Number of encoder layers |
| V | Vocabulary size |
| T | Input sequence length |

### Attention Head Dimension

{{< katex displayMode=true >}}
d_k=d_v=\frac{d}{H}
{{< /katex >}}

### Multi-Head Attention

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{weights}}&=4d^2\\[8pt]
P_{\text{weights+biases}}&=4d^2+4d
\end{aligned}
{{< /katex >}}

### Feed-Forward Network

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{weights}}&=2df\\[8pt]
P_{\text{weights+biases}}&=2df+f+d
\end{aligned}
{{< /katex >}}

### Two Layer Normalization Operations

{{< katex displayMode=true >}}
P_{\text{LN}}=4d
{{< /katex >}}

### Single Encoder Layer

{{< katex displayMode=true >}}
\begin{aligned}
P_{\text{weights only}}&=4d^2+2df\\[8pt]
P_{\text{lecture}}&=4d^2+2df+f+d\\[8pt]
P_{\text{complete}}&=4d^2+2df+f+9d
\end{aligned}
{{< /katex >}}

### Encoder Stack

{{< katex displayMode=true >}}
P_{\text{stack}}=N(4d^2+2df+f+9d)
{{< /katex >}}

### Token Embeddings

{{< katex displayMode=true >}}
P_{\text{embedding}}=Vd
{{< /katex >}}

### Attention Matrix Size

{{< katex displayMode=true >}}
\text{Elements per head}=T^2
{{< /katex >}}

The attention matrix is an intermediate activation, not a trainable parameter. The same applies to the query, key and value activations, softmax outputs and contextualized token representations.

Also, these parameter formulas should not be applied blindly to every modern LLM. Architectures using grouped-query attention, multi-query attention, gated feed-forward networks or RMS normalization will have different parameter counts.
