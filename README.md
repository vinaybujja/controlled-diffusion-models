# Controlled Image Synthesis using Conditional Diffusion Models

A PyTorch implementation of **Conditional Denoising Diffusion Probabilistic Models (DDPM)** with multi-schedule noise dynamics (**Linear, Cosine, Sigmoid**), **Classifier-Free Guidance (CFG)**, and **Differentiable Reward Guidance** for controlled image generation.

---

## 🌟 Key Highlights & Features

- **Multi-Schedule Diffusion Dynamics**:
  - **Linear Schedule** (Ho et al., 2020)
  - **Cosine Schedule** (Nichol & Dhariwal, 2021)
  - **Sigmoid Schedule** (Kingma et al., 2021 / Jabri et al., 2022)
- **Conditioned U-Net Architecture**:
  - Sinusoidal Timestep Embeddings + 2-layer MLP projection
  - Class Label Embeddings with learned Null Token ($\emptyset$)
  - Residual Convolutional Blocks + Group Normalization + SiLU activations
  - Multi-Head Spatial Self-Attention in bottleneck and intermediate layers
- **Classifier-Free Guidance (CFG)**:
  - Joint conditional/unconditional training via random condition dropout ($p_{\text{uncond}} \approx 0.15$)
  - Real-time controllable guidance scale parameter $w \in [0.0, 7.5]$ to dial between sample diversity and fidelity.
- **Reward Guidance**:
  - Differentiable steering using Tweedie's clean image estimator $\hat{x}_0(x_t)$
  - Backpropagates reward gradients $\nabla_{x_t} R(\hat{x}_0(x_t))$ directly into the reverse posterior mean
  - Built-in reward functions for **Brightness**, **Contrast**, **Symmetry**, and **Custom Classifiers**.
- **Dataset Support**:
  - Fashion-MNIST (default, 28x28, 10 classes)
  - MNIST (28x28 digits)
  - CIFAR-10 (32x32 RGB, 10 classes)
  - Synthetic Shapes (zero-dependency offline dataset)

---

## 📐 Mathematical Formulation

### 1. Forward Diffusion Process $q(x_t | x_0)$
At any timestep $t \in [1, T]$, noise is injected directly into clean data $x_0$:
$$q(x_t \mid x_0) = \mathcal{N}\left(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) \mathbf{I}\right)$$
$$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$$
where $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{i=1}^t \alpha_i$.

---

### 2. Noise Schedules
1. **Linear Schedule**:
   $$\beta_t = \beta_1 + \frac{t - 1}{T - 1} (\beta_T - \beta_1)$$
2. **Cosine Schedule**:
   $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos\left(\frac{t/T + s}{1 + s} \cdot \frac{\pi}{2}\right)^2, \quad \beta_t = \text{clip}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t-1}}, \max=0.999\right)$$
3. **Sigmoid Schedule**:
   $$\beta_t = \sigma\left(\text{linspace}(-6, 6, T)\right) \cdot (\beta_{\text{end}} - \beta_{\text{start}}) + \beta_{\text{start}}$$

---

### 3. Reverse Diffusion Process $p_\theta(x_{t-1} | x_t, c)$
The parameterized reverse step estimates the Gaussian posterior:
$$p_\theta(x_{t-1} \mid x_t, c) = \mathcal{N}\left(x_{t-1}; \boldsymbol{\mu}_\theta(x_t, t, c), \tilde{\beta}_t \mathbf{I}\right)$$
$$\boldsymbol{\mu}_\theta(x_t, t, c) = \frac{1}{\sqrt{\alpha_t}} \left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(x_t, t, c)\right)$$

---

### 4. Classifier-Free Guidance (CFG)
During training, conditioning labels $c$ are randomly replaced with a null token $\emptyset$ with probability $p_{\text{uncond}}$. During sampling, predictions are linearly interpolated:
$$\hat{\boldsymbol{\epsilon}}_\theta(x_t, c) = \boldsymbol{\epsilon}_\theta(x_t, \emptyset) + \gamma \cdot \left(\boldsymbol{\epsilon}_\theta(x_t, c) - \boldsymbol{\epsilon}_\theta(x_t, \emptyset)\right)$$
- $\gamma = 1.0$: Standard conditional DDPM
- $\gamma = 0.0$: Unconditional DDPM
- $\gamma > 1.0$ (e.g. $3.0 \sim 7.5$): Amplified class conditioning and sharpness

---

### 5. Reward Guidance Steering
Given an arbitrary differentiable objective $R(x)$, we estimate clean image $\hat{x}_0(x_t)$ via Tweedie's formula:
$$\hat{x}_0(x_t) = \frac{x_t - \sqrt{1 - \bar{\alpha}_t} \hat{\boldsymbol{\epsilon}}}{\sqrt{\bar{\alpha}_t}}$$
We then shift the reverse mean trajectory along the gradient of the reward:
$$\tilde{\boldsymbol{\mu}}_t = \boldsymbol{\mu}_t + \lambda \cdot \sigma_t^2 \nabla_{x_t} R\left(\hat{x}_0(x_t)\right)$$
where $\lambda$ controls guidance strength.

---

## 🚀 Quickstart & Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run Automated Tests
```bash
python -m unittest tests/test_diffusion.py
```

### 3. Run Interactive Experiment Benchmark
Runs an instant end-to-end suite generating schedule curves, trajectory strips, CFG sweeps, and reward guidance plots:
```bash
python interactive_demo.py
```

### 4. Train Conditional Diffusion Model
```bash
# Train on Fashion-MNIST with Cosine Schedule (CPU or GPU)
python train.py --dataset fashion_mnist --schedule cosine --epochs 10 --batch_size 64 --device cuda

# Train on MNIST digits with Sigmoid Schedule
python train.py --dataset mnist --schedule sigmoid --epochs 10 --batch_size 64

# Fast offline synthetic shapes training
python train.py --dataset synthetic --schedule cosine --epochs 5 --batch_size 32 --device cpu
```

### 5. Controlled Sampling & Visual Experiments
```bash
# 1. Generate full class grid
python sample.py --mode grid --dataset fashion_mnist --schedule cosine --cfg_scale 3.0

# 2. Sweep Classifier-Free Guidance scales (0.0 to 7.5)
python sample.py --mode cfg_sweep --dataset fashion_mnist

# 3. Apply Reward Guidance (e.g. Target Brightness / High Contrast / Symmetry)
python sample.py --mode reward --reward_type brightness --dataset fashion_mnist

# 4. Export step-by-step reverse diffusion trajectory strip (T -> 0)
python sample.py --mode trajectory --dataset fashion_mnist --schedule cosine
```

---

## 📁 Repository Structure

```
controlled_diffusion/
├── diffusion/
│   ├── schedules.py       # Linear, Cosine, Sigmoid noise schedules & NoiseScheduler
│   ├── ddpm.py            # Forward diffusion (q_sample) & Reverse sampling (p_sample)
│   └── guidance.py        # CFG blending & Tweedie reward gradient computation
├── models/
│   ├── unet.py            # Conditional U-Net with Time/Class Embeddings & Self-Attention
│   └── rewards.py         # Differentiable Reward Functions (Brightness, Contrast, Symmetry)
├── utils/
│   ├── datasets.py        # Dataset loaders (Fashion-MNIST, MNIST, CIFAR-10, Synthetic)
│   └── visualization.py   # Schedule comparisons, CFG grids, trajectory strips
├── train.py               # Configurable training loop with condition dropout
├── sample.py              # Controlled generation script (CFG sweeps, rewards, trajectories)
├── interactive_demo.py    # Instant end-to-end benchmark & demo runner
├── tests/
│   └── test_diffusion.py  # Unit tests for schedules, U-Net, CFG, and rewards
├── requirements.txt       # Dependencies
└── README.md              # Documentation & mathematical explanations
```

---

## 💼 Interview & Resume Talking Points

1. **Why Cosine & Sigmoid schedules over Linear?**
   - In standard Linear schedules, $\beta_t$ increases rapidly towards the end of diffusion, which often destroys signal too quickly in the initial steps and leaves little information for fine details. Cosine and Sigmoid schedules provide a smoother S-curve transition of $\bar{\alpha}_t$, preserving structural information longer and preventing gray/washed-out artifacts.

2. **Classifier-Free Guidance (CFG) vs. Classifier Guidance:**
   - Traditional Classifier Guidance requires training a separate noise-aware classifier $p(y | x_t)$ at every noise level $t$, which is computationally expensive and prone to adversarial gradient vulnerabilities.
   - Classifier-Free Guidance trains a single diffusion model to jointly predict both unconditional and conditional scores via condition dropout, eliminating the need for a separate classifier while achieving state-of-the-art FID and prompt adherence.

3. **Reward Guidance without Model Retraining:**
   - By leveraging Tweedie's formula, we estimate the clean image $\hat{x}_0$ at each step $t$ and differentiate arbitrary loss/reward objectives $R(\hat{x}_0)$ back to $x_t$. This allows steering generations at test time without touching the model weights.
