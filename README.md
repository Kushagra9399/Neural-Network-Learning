# ⚙  NumPy-from-Scratch Next Word Predictor

This project implements a complete Deep Neural Network (DNN) entirely from scratch using only **NumPy** to perform next-word language modeling (next-word prediction) on a customized text corpus.

---

## ✨ Features
- **Pure NumPy Implementation**: No deep learning frameworks (`TensorFlow`/`PyTorch`) are used.
- **Slide-Window Corpus Processing**: Tokenizes text, handles custom punctuations, builds a vocabulary index dynamically, and structures sequence prediction training datasets with left-padding support.
- **4-Layer Architecture**: Features 1 input layer, 3 hidden dense layers with ReLU activation, and a final Softmax output classification layer.
- **Stable Mathematically**: Custom numerically-stable Softmax activation and Categorical Cross-Entropy loss functions.
- **Exact Gradient Propagation**: Fully derived manual backpropagation equations using matrix calculus and the Chain Rule.

---

##   Model Architecture & Math

```
  [Input Sequence (10 IDs)]
              └──> X @ W1 + b1  ➔ ReLU  ➔  h1  (16 units)
              └──> h1 @ W2 + b2 ➔ ReLU  ➔  h2  (64 units)
              └──> h2 @ W3 + b3 ➔ ReLU  ➔  h3  (32 units)
              └──> h3 @ W4 + b4 ➔ Softmax ➔ y_pred (Vocabulary Size)
```

### 1. Forward Equations
- **Hidden Layer ($l ∈ \{1, 2, 3\}$)**:
  $$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$$
  $$A^{[l]} = \max(0, Z^{[l]})$$
  *(where $A^{[0]} = X$)*

- **Output Layer ($l = 4$)**:
  $$Z^{[4]} = A^{[3]} W^{[4]} + b^{[4]}$$
  $$A^{[4]} = \text{Softmax}(Z^{[4]}) = \frac{e^{Z^{[4]} - \max(Z^{[4]})}}{\sum e^{Z^{[4]} - \max(Z^{[4]})}}$$

### 2. Loss Function
We optimize **Categorical Cross-Entropy Loss** over $m$ samples:
$$\mathcal{L} = -\frac{1}{m} \sum_{i=1}^m \log(\hat{y}_{i, y_i})$$
where $y_i$ is the ground-truth index for sequence $i$.

### 3. Backward Pass (Gradients)
- **Output error (Softmax + Cross Entropy simplified gradient)**:
  $$dZ^{[4]} = \frac{\hat{Y} - Y}{m}$$
- **Parameter Gradients**:
  $$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = (A^{[l-1]})^T dZ^{[l]}$$
  $$\frac{\partial \mathcal{L}}{\partial b^{[l]}} = \sum_{\text{rows}} dZ^{[l]}$$
- **Hidden Error backpropagation (with ReLU derivative)**:
  $$dZ^{[l-1]} = (dZ^{[l]} (W^{[l]})^T) \odot \mathbb{I}(Z^{[l-1]} > 0)$$

---

## ☑  Pipeline Walkthrough

1. **Text Preprocessing**: Normalizes letters, strips punctuations, assigns unique integer indices to each vocabulary word, and defines `<padding>` tokens.
2. **Sliding-Window Dataset**: Splits text into chunks of up to 10 context words to predict the target index $11^{\text{th}}$ word.
3. **Parameter Initialization**: Utilizes **He (Kaiming) Normal** initialization strategy for active ReLU units to prevent gradient vanishing/explosion during training.
4. **Optimization Loop**: Runs forward passes, calculates metrics, computes gradients backward, and applies Gradient Descent updating step rules using a steady learning rate.
5. **Inference Function**: Cleans arbitrary text sentences, encodes them, feeds them into the model, and decodes the argmax output probability distribution to yield the best prediction.
