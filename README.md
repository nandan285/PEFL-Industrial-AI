# 🔐 Privacy-Enhanced Federated Learning for Industrial AI (PEFL-Industrial-AI)

An implementation of **Privacy-Enhanced Federated Learning (PEFL)** designed to improve data privacy and communication security in Industrial Artificial Intelligence (IAI) environments.

The project explores the integration of Federated Learning, Differential Privacy, and lattice-based cryptographic techniques to enable secure collaborative model training without requiring clients to share their raw training data.

---

## 📌 Project Overview

Industrial AI applications often require data from multiple distributed devices, organizations, or industrial participants to train accurate machine learning models.

However, sharing raw data introduces privacy and security risks.

This project implements a Privacy-Enhanced Federated Learning framework in which multiple clients collaboratively train a global machine learning model while protecting their local data and model updates using privacy-preserving mechanisms.

### Key Objectives

- Preserve the privacy of distributed client data.
- Enable collaborative model training without sharing raw datasets.
- Apply Differential Privacy to reduce information leakage.
- Explore lattice-based cryptographic techniques for secure aggregation.
- Evaluate model performance under different privacy configurations.
- Analyze communication overhead and the impact of potential client collusion.

---

## 🏗️ System Architecture

The proposed framework consists of three major entities:

### 1. Key Generation Center (KGC)
- Responsible for cryptographic key generation and distribution.
- Supports the cryptographic operations used in the framework.
- Acts as the trusted authority in the assumed system model.

### 2. Cloud Server (CS)
- Coordinates federated learning operations.
- Receives protected model updates from participating clients.
- Performs aggregation without directly accessing raw client training data.

### 3. Participating Clients
- Maintain their own local datasets.
- Train local models independently.
- Apply privacy-preserving mechanisms to model updates.
- Send protected updates for global aggregation.

### Federated Learning Workflow

1. The KGC generates and distributes cryptographic keys.
2. The cloud server initializes the global model.
3. Participating clients receive the global model.
4. Each client performs local training using its private dataset.
5. Privacy-preserving mechanisms are applied to local model updates.
6. Protected updates are transmitted to the cloud server.
7. The server aggregates the updates.
8. The updated global model is distributed to clients.
9. The process repeats for multiple communication rounds.

---

## 🔒 Privacy and Security Mechanisms

The project explores multiple privacy-enhancing techniques.

### 1. Federated Learning
- Raw client datasets remain locally stored.
- Only model updates are communicated.
- Collaborative training is performed through global model aggregation.

### 2. Differential Privacy
- Uses gradient clipping to bound individual contributions.
- Adds calibrated noise to model updates.
- Supports privacy-utility trade-off analysis.
- Evaluates model performance under different privacy budgets.

### 3. Lattice-Based Cryptographic Techniques
The implementation includes cryptographic components associated with:

- Ring Learning With Errors (Ring-LWE).
- Approximate Learning With Errors (A-LWE).
- Brakerski-Gentry-Vaikuntanathan (BGV) encryption.
- Cryptographic key generation and management.

These components are explored to support secure handling and aggregation of protected model updates.

---

## 🧠 Machine Learning Model

The project uses a Convolutional Neural Network (CNN) for image classification.

### CNN Architecture

| Layer | Configuration |
|---|---|
| Input | 28 × 28 grayscale image |
| Convolution | 1 input channel, 32 filters |
| Activation | ReLU |
| Pooling | Max Pooling (2 × 2) |
| Fully Connected | 5408 → 10 |
| Output | 10 classification classes |

The CNN is trained collaboratively across multiple federated clients.

---

## 📊 Dataset

**MNIST Handwritten Digit Dataset**

- 60,000 training images.
- 10,000 testing images.
- Image dimensions: 28 × 28 pixels.
- Number of classes: 10 (digits 0–9).
- Image format: Grayscale.

The dataset is distributed among participating clients for federated training.

Raw training data remains locally available to the clients during the federated learning process.

---

## ⚙️ Experimental Configuration

The following parameters represent the project's experimental configuration and can be adjusted through `config.py`.

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Model | CNN |
| Number of Clients | 3 |
| Communication Rounds | 10 |
| Batch Size | 64 |
| Learning Rate | 0.01 |
| Differential Privacy Epsilon | 2 |
| Delta | 1e-5 |
| Noise Scale | 0.001 |
| Column Ratio | 1.0 |

---

## 📁 Project Structure

```text
PEFL-Industrial-AI/
│
├── README.md
├── main.py
├── config.py
├── calibrate_epsilon.py
├── draw_digit.py
├── digit.png
├── global_model.pth
│
├── data/
│   └── MNIST/
│       └── raw/
│
├── models/
│   └── cnn_model.py
│
├── utils/
│   ├── alwe.py
│   ├── bgv.py
│   ├── evaluation.py
│   ├── kgc.py
│   ├── pefl_encryption.py
│   └── train.py
│
└── results/
    ├── accuracy.png
    ├── loss.png
    ├── collusion_data.csv
    ├── comm_cost_vs_clients.csv
    ├── delta_vs_accuracy.csv
    ├── metrics_eps_0.5.csv
    ├── metrics_eps_1.25.csv
    ├── metrics_eps_2.0.csv
    ├── Fig_3a.png
    ├── Fig_3b.png
    ├── Fig_3c.png
    ├── Fig_3d.png
    ├── Fig