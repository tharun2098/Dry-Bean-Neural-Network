# Dry Bean Classification Using a Multi-Layer Neural Network from Scratch

## 1. Project Overview

This project focuses on developing and evaluating a multi-layer fully connected neural network for the classification of Dry Bean varieties. The neural network is implemented from scratch using Python and NumPy, without using deep learning frameworks to perform the neural network training.

The main purpose is to understand how neural networks operate internally, including forward propagation, activation functions, backpropagation, gradient calculation, optimisation algorithms and regularisation techniques.

The project also investigates how different neural network architectures, activation functions and optimisation methods influence classification performance. Several experiments are conducted, and their results are compared using validation and testing metrics.

## 2. Project Objectives

The main objectives of this project are:

- To understand the mathematical principles behind multi-layer neural networks.
- To implement Sigmoid, ReLU and Softmax activation functions.
- To develop forward propagation and backward propagation algorithms.
- To implement inverted dropout for regularisation.
- To implement Stochastic Gradient Descent (SGD) and Momentum optimisation.
- To create a configurable neural network using object-oriented programming.
- To investigate the impact of different architectures and activation functions.
- To evaluate classification performance using accuracy, precision, recall and F1-score.

## 3. Dataset Description

The project uses the **UCI Dry Bean Dataset**, which contains measurements extracted from images of seven different varieties of dry beans.

The dataset contains numerical characteristics describing the shape, size and geometric properties of individual beans. These measurements are used as input features for the neural network to predict the corresponding bean variety.

**Dataset source:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

### Dataset Summary

| Description | Value |
|---|---:|
| Original records | 13,611 |
| Duplicate records removed | 68 |
| Final records | 13,543 |
| Input features | 16 |
| Classification classes | 7 |
| Missing values | 0 |

### Classification Categories

The seven bean varieties are:

1. BARBUNYA
2. BOMBAY
3. CALI
4. DERMASON
5. HOROZ
6. SEKER
7. SIRA

## 4. Data Preprocessing

Data preprocessing was performed before training the neural network to improve the quality and consistency of the input data.

The original dataset was loaded and examined to understand its structure, feature types, class distribution and missing values.

The following preprocessing operations were performed:

**Duplicate removal:** The dataset initially contained 68 duplicate records. These were removed to prevent repeated observations from unnecessarily influencing model training.

**Missing value inspection:** All dataset columns were checked for missing values. No missing values were identified.

**Feature and target separation:** The 16 numerical features were separated from the target variable, which represents the seven bean categories.

**Feature scaling:** StandardScaler was used to standardise numerical features. The scaler was fitted using the training data to avoid information leakage from the validation and test datasets.

**Data splitting:** The cleaned dataset was divided into training, validation and testing subsets using stratified sampling.

### Dataset Split

| Dataset | Number of samples |
|---|---:|
| Training | 9,480 |
| Validation | 2,031 |
| Testing | 2,032 |
| Total | 13,543 |

The training dataset was used to optimise model parameters, the validation dataset was used to compare model configurations, and the testing dataset was used for final performance evaluation.

## 5. Neural Network Implementation

A fully connected multi-layer neural network was developed using NumPy. The implementation includes the mathematical operations required to train a neural network without relying on an external deep learning framework.

### 5.1 Activation Functions

Three activation functions were implemented.

**Sigmoid:** The sigmoid function transforms input values into a range between zero and one. It is useful for introducing non-linearity, although it can suffer from vanishing gradients for very large or very small input values.

**ReLU:** The Rectified Linear Unit function returns zero for negative input values and returns the input itself for positive values. It is computationally efficient and commonly used in hidden layers.

**Softmax:** The Softmax function converts output scores into a probability distribution across the seven classification categories. It is used in the output layer for multi-class classification.

Both forward and backward calculations were implemented for the activation functions.

### 5.2 Forward Propagation

Forward propagation passes input features through the network layer by layer.

Each fully connected layer calculates a weighted sum of its inputs and adds a bias term. The selected activation function is then applied to generate the layer output.

The process continues through the hidden layers until the output layer produces class probabilities using Softmax.

### 5.3 Backpropagation

Backpropagation calculates how much each network parameter contributes to the prediction error.

The categorical cross-entropy loss is used to measure the difference between predicted class probabilities and actual class labels.

Gradients are calculated and propagated backwards through the network. These gradients are then used by the optimisation algorithm to update weights and biases.

### 5.4 Inverted Dropout

Inverted dropout was implemented as a regularisation technique to reduce overfitting.

During training, a random proportion of hidden layer activations is temporarily deactivated. The remaining activations are scaled to maintain their expected magnitude.

During testing, dropout is disabled and the complete network is used for predictions.

## 6. Optimisation Algorithms

Two optimisation algorithms were implemented.

**Stochastic Gradient Descent (SGD):**

SGD updates network weights and biases using gradients calculated from training batches. It provides a straightforward approach to minimising the loss function.

**SGD with Momentum:**

Momentum incorporates information from previous parameter updates to improve the direction and consistency of optimisation. It can help reduce fluctuations during training and accelerate convergence.

These optimisation methods were compared through different experimental configurations.

## 7. Experimental Model Configurations

Four neural network configurations were evaluated.

| Model | Architecture | Activation | Optimiser | Dropout |
|---|---|---|---|---:|
| Model 1 – Baseline SGD | [64] | ReLU | SGD | 0.0 |
| Model 2 – Deep Momentum | [128, 64] | ReLU | Momentum | 0.0 |
| Model 3 – Dropout Momentum | [128, 64] | ReLU | Momentum | 0.2 |
| Model 4 – Sigmoid Momentum | [64] | Sigmoid | Momentum | 0.0 |

The experiments were designed to examine the influence of network depth, activation functions, optimisation methods and dropout regularisation.

## 8. Experimental Results and Evaluation

The models were evaluated using accuracy, precision, recall and F1-score.

### Final Test Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline SGD | 92.27% | 92.34% | 92.27% | 92.29% |
| Deep Momentum | 92.18% | 92.22% | 92.18% | 92.19% |
| Dropout Momentum | 92.18% | 92.18% | 92.18% | 92.17% |
| Sigmoid Momentum | 90.75% | 90.75% | 90.75% | 90.70% |

The baseline SGD configuration achieved the highest test accuracy among the four evaluated configurations.

The results indicate that increasing network depth and introducing Momentum did not automatically improve classification performance. The Sigmoid configuration achieved lower performance than the ReLU-based configurations in this experiment.

### Selected Model

**Model 1 – Baseline SGD** was selected as the best-performing configuration based on the recorded test comparison.

Its final test accuracy was 92.27%, demonstrating that a relatively simple neural network architecture can achieve strong classification performance on the Dry Bean dataset.

## 9. Class-wise Performance

The classification report was also examined to understand how effectively the selected model predicted each bean variety.

| Bean variety | Precision | Recall | F1-score |
|---|---:|---:|---:|
| BARBUNYA | 0.96 | 0.91 | 0.94 |
| BOMBAY | 1.00 | 0.99 | 0.99 |
| CALI | 0.94 | 0.94 | 0.94 |
| DERMASON | 0.92 | 0.90 | 0.91 |
| HOROZ | 0.94 | 0.96 | 0.95 |
| SEKER | 0.94 | 0.95 | 0.95 |
| SIRA | 0.85 | 0.88 | 0.86 |

The results show that BOMBAY achieved the strongest classification performance, while SIRA had comparatively lower precision and recall. This suggests that some bean categories are more difficult to distinguish using the selected features and network configuration.

## 10. Visualisations and Evaluation Files

The results directory contains the visual outputs and supporting evaluation files generated during the experiments.

These include:

- Training accuracy curve.
- Training loss curve.
- Feature distribution visualisations.
- Dataset class distribution.
- Feature correlation matrix.
- Confusion matrix.
- Validation accuracy comparison.
- Validation loss comparison.
- Validation metrics comparison.
- Class-wise performance results.
- Training history and saved model parameters.

These outputs support the evaluation of training behaviour, model performance and classification errors.

## 11. Repository Structure

```text
Dry-Bean-Neural-Network/
│
├── Dry_Bean_Neural_Network.ipynb
│
├── README.md
│
└── results/
    ├── accuracy_curve.png
    ├── loss_curve.png
    ├── class_distribution.png
    ├── feature_distributions.png
    ├── correlation_matrix.png
    ├── confusion_matrix.png
    ├── validation_accuracy_comparison.png
    ├── validation_loss_comparison.png
    ├── validation_metrics_comparison.png
    ├── Final_Test_Results.csv
    ├── Class_Performance.csv
    ├── Class_Labels.csv
    ├── Per_Class_Accuracy.csv
    ├── Training_History.csv
    ├── Validation_Model_Comparison.csv
    └── Saved model parameter files
```

## 12. Technologies Used

- Python – Main programming language.
- NumPy – Neural network calculations and mathematical operations.
- Pandas – Dataset loading and data manipulation.
- Matplotlib – Data visualisation and training graphs.
- Scikit-learn – Data preprocessing, splitting and evaluation utilities.
- Google Colab – Development and execution environment.
- GitHub – Source code management and version history.

## 13. Conclusion

This project demonstrates the development of a multi-layer neural network for multi-class Dry Bean classification using NumPy.

The implementation covers important neural network concepts, including activation functions, forward propagation, backpropagation, inverted dropout and optimisation algorithms.

Four experimental configurations were evaluated to investigate the effects of architecture, activation function, optimiser and dropout. The baseline SGD model achieved the highest recorded test accuracy of 92.27%, with a precision of 92.34%, recall of 92.27% and F1-score of 92.29%.

Overall, the project provides practical experience in implementing neural network algorithms from their mathematical foundations and evaluating their performance on a real-world classification dataset.

## 14. Dataset Reference

Koklu, M. and Ozkan, I.A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.

Dataset: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

## 15. Project Repository

GitHub: https://github.com/tharun2098/Dry-Bean-Neural-Network
