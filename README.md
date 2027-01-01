# Dry Bean Classification Using a Multi-Layer Neural Network from Scratch

## 1. Project Overview

This project focuses on the development and evaluation of a multi-layer fully connected neural network for classifying seven different varieties of dry beans using the Dry Bean Dataset. The neural network is implemented from scratch using Python and NumPy, without relying on deep learning frameworks such as TensorFlow or PyTorch for model construction and training.

The primary aim of this project is to explore and understand the fundamental principles behind artificial neural networks. These include forward propagation, activation functions, loss calculation, backpropagation, gradient computation and optimisation algorithms. Different regularisation techniques are also investigated to understand how they can improve model generalisation and reduce overfitting.

Furthermore, the project compares different neural network architectures, activation functions, optimisation methods and dropout configurations. Their effects on training behaviour and classification performance are evaluated using validation and test data. The experiments help identify an appropriate model configuration for accurately classifying dry bean varieties.

## 2. Project Objectives

The main objectives of this project are:

- To select and analyse the Dry Bean Dataset for a multi-class classification problem.
- To perform data preprocessing, feature scaling and exploratory data analysis.
- To implement Sigmoid, ReLU and Softmax activation functions using NumPy.
- To implement forward propagation and backpropagation manually.
- To investigate inverted dropout as a regularisation technique.
- To implement and compare different optimisation algorithms.
- To develop a configurable multi-layer neural network supporting different architectures and hyperparameters.
- To evaluate model performance using accuracy, precision, recall and F1-score.
- To compare different model configurations and identify the best-performing model using validation results.

## 3. Dataset Description

This project uses the **Dry Bean Dataset**, obtained from the UCI Machine Learning Repository.

**Dataset source:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

The dataset contains numerical measurements extracted from images of dry beans. Each record represents an individual bean sample described through geometric and shape-related measurements.

### 3.1 Dataset Information

| Attribute | Description |
|---|---|
| Dataset name | Dry Bean Dataset |
| Source | UCI Machine Learning Repository |
| Original records | 13,611 |
| Records after duplicate removal | 13,543 |
| Input features | 16 |
| Classification classes | 7 |
| Data type | Numerical |
| Problem type | Multi-class classification |
### 3.2 Classification Categories

The seven bean varieties are:

1. Seker
2. Barbunya
3. Bombay
4. Cali
5. Dermosan
6. Horoz
7. Sira

### 3.3 Input Features

The dataset contains 16 numerical features:

- Area
- Perimeter
- Major Axis Length
- Minor Axis Length
- Aspect Ratio
- Eccentricity
- Convex Area
- Equivalent Diameter
- Extent
- Solidity
- Roundness
- Compactness
- Shape Factor 1
- Shape Factor 2
- Shape Factor 3
- Shape Factor 4

These measurements describe the physical dimensions and geometric characteristics of the beans.

### 3.4 Reason for Dataset Selection

The Dry Bean Dataset was selected because it provides a suitable multi-class classification problem for implementing a neural network from scratch. It contains multiple numerical features and seven target categories, making it useful for investigating how different neural network configurations influence classification performance.

**##4. Data Preprocessing**
Data preprocessing is an essential stage in preparing the Dry Bean Dataset for neural network training. Since neural networks are sensitive to input quality, feature scale and target representation, appropriate preprocessing techniques are applied to improve training stability and model performance.

The following operations are performed:
1. Dataset loading: The original Excel dataset is loaded using Python libraries for data inspection and preparation.
2. Duplicate removal: Duplicate observations are identified and removed to reduce repeated information and improve data quality.
3. Feature and target separation: The 16 numerical measurements are separated from the target variable, which represents the bean classification category.
4. Label encoding: The seven bean categories are converted into numerical labels so that they can be processed by the neural network.
5. One-hot encoding: The numerical class labels are transformed into one-hot encoded vectors to support multi-class classification using the Softmax output layer.
6. Data splitting: Stratified splitting is used to divide the dataset into training, validation and testing subsets while maintaining the approximate class distribution.
7. Feature scaling: StandardScaler standardises the numerical input features. This helps prevent features with larger numerical ranges from dominating the learning process.
Dataset splitting
Dataset split	Number of samples
Training	9,480
Validation	2,031
Testing	2,032
Total	13,543
The StandardScaler is fitted exclusively on the training dataset. The same fitted transformation is then applied to the validation and testing datasets. This approach prevents information from the evaluation datasets from influencing the scaling process and helps reduce data leakage.

**##5. Exploratory Data Analysis**

Exploratory Data Analysis (EDA) is performed to understand the structure, quality and characteristics of the Dry Bean Dataset before developing the neural network. It helps identify patterns, possible data-quality issues and relationships between numerical features.

The analysis includes:
1. Dataset dimensions and feature information: The number of observations, input features and target classes are examined to understand the overall dataset structure.
2. Missing-value inspection: The dataset is checked for missing observations to identify incomplete records that could affect model training.
3. Duplicate-record inspection: Duplicate observations are examined to assess data consistency and avoid unnecessary repetition.
4. Class distribution analysis: The distribution of the seven bean categories is investigated to identify whether the dataset is balanced or contains differences in class representation.
5. Feature distribution analysis: Statistical summaries and visualisations are used to examine the distribution and variation of numerical features, including their ranges and potential outliers.
6. Correlation analysis: Relationships between numerical features are examined using a correlation matrix to identify strongly associated variables and possible feature redundancy.
The visualisations provide an overview of the dataset and help identify differences in the numerical characteristics of the bean categories. These findings support decisions about preprocessing, feature scaling and subsequent neural network experiments.

## 6. Neural Network Architecture

A fully connected multi-layer neural network is developed using NumPy.

The network consists of:

- An input layer containing 16 input features.
- One or more configurable hidden layers.
- An output layer containing seven neurons representing the seven bean categories.

The architecture is configurable, allowing the number of hidden layers and neurons to be adjusted during experimentation.

### 6.1 Forward Propagation

Forward propagation passes the input data through the network to generate predictions.

Each layer performs a weighted calculation followed by an activation function:

Z = XW + b

A = f(Z)

Where:

- X represents the input or previous layer activation.
- W represents the weight matrix.
- b represents the bias.
- f represents the activation function.
- A represents the output activation.

The final output layer uses Softmax to generate class probabilities.

### 6.2 Backpropagation

Backpropagation calculates gradients of the loss function with respect to the network weights and biases.

These gradients are propagated backwards through the network and used to update model parameters.

The implementation uses the combined Softmax and cross-entropy gradient:

δ = (P - Y) / m

Where P represents predicted probabilities, Y represents the one-hot encoded target labels and m represents the batch size.

## 7. Activation Functions

Three activation functions are implemented.

### 7.1 Sigmoid

The Sigmoid function converts values into a range between zero and one.

σ(x) = 1 / (1 + e⁻ˣ)

**Advantages:**
- Produces smooth outputs.
- Useful for understanding activation behaviour.
- Outputs values between zero and one.

**Disadvantages:**
- Can suffer from the vanishing gradient problem.
- May result in slower learning in deeper networks.

### 7.2 ReLU

The Rectified Linear Unit function is defined as:

ReLU(x) = max(0, x)

**Advantages:**
- Computationally efficient.
- Helps reduce the vanishing gradient problem for positive inputs.
- Commonly used in hidden layers.

**Disadvantages:**
- Some neurons can become inactive when their inputs remain negative.

### 7.3 Softmax

Softmax converts output values into class probabilities.

Softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ

It is suitable for multi-class classification because it generates a probability distribution across the seven bean categories.

A numerical gradient check is also included to verify the Softmax backward calculation.

## 8. Dropout Regularisation

Inverted dropout is implemented to reduce overfitting during neural network training.

During training, a proportion of hidden-layer neurons are randomly deactivated. The remaining activations are scaled according to the dropout probability.

A = (A × M) / (1 - p)

Where:

- A represents the original activations.
- M represents the randomly generated dropout mask.
- p represents the dropout probability.

The same dropout mask is applied during backpropagation to calculate the appropriate gradients.

During testing and prediction, dropout is disabled so the network uses all its learned neurons.

## 9. Optimisation Algorithms

Two optimisation algorithms are implemented.

### 9.1 Stochastic Gradient Descent (SGD)

SGD updates weights and biases using the calculated gradients.

W(new) = W(old) - ηdW

Where η represents the learning rate and dW represents the weight gradient.

SGD is used as a baseline optimisation method.

### 9.2 SGD with Momentum

Momentum improves gradient-based optimisation by considering previous updates.

It can help improve convergence and reduce fluctuations during training.

The implementation uses momentum to update the network parameters.

## 10. Experimental Setup

Five different configurations are evaluated to investigate the effects of network architecture, activation functions, optimisers, dropout and learning-rate decay.

| Experiment | Hidden layers | Activation | Optimiser | Dropout |
|---|---|---|---|---|
| Model 1 | [64] | ReLU | SGD | None |
| Model 2 | [128, 64] | ReLU | Momentum | None |
| Model 3 | [128, 64] | ReLU | Momentum | 0.2 |
| Model 4 | [64] | Sigmoid | Momentum | None |
| Model 5 | [128, 64] | ReLU | Momentum with learning-rate decay | 0.2 |

The experiments use the same training, validation and testing split to support a fair comparison.

The learning rate, momentum coefficient, batch size and other training parameters are configured in the notebook.

## 11. Model Training and Validation

The neural network is trained using mini-batch gradient-based optimisation.

The training process includes:

1. Initialising weights and biases.
2. Performing forward propagation.
3. Calculating the cross-entropy loss.
4. Performing backpropagation.
5. Updating parameters using the selected optimiser.
6. Monitoring validation loss and accuracy.
7. Applying early stopping when validation performance stops improving.

The validation dataset is used to compare the experimental configurations and select the best model.

The final test dataset is used to evaluate the selected model on unseen data.

## 12. Results and Performance Evaluation

The selected model is:

**Model 3 – Dropout Momentum**

The model uses two hidden layers containing 128 and 64 neurons, ReLU activation, Momentum optimisation and a dropout rate of 0.2.

### 12.1 Final Test Results

The latest completed evaluation produced the following results:

| Evaluation metric | Result |
|---|---:|
| Test Accuracy | 92.57% |
| Test Precision | 92.56% |
| Test Recall | 92.57% |
| Test F1-score | 92.56% |
| Validation Loss | 0.2012 |
| Validation Accuracy | 92.71% |

These results indicate that the selected neural network achieved approximately 92.57% accuracy on the unseen test dataset.

### 12.2 Evaluation Metrics

- **Accuracy:** Measures the proportion of correctly classified samples.
- **Precision:** Measures how many predicted class assignments are correct.
- **Recall:** Measures how many actual class samples are correctly identified.
- **F1-score:** Provides a balance between precision and recall.
- **Confusion matrix:** Shows correct and incorrect predictions for each class.

### 12.3 Generated Visualisations and Files

The notebook generates the following outputs:

| File | Purpose |
|---|---|
| accuracy_curve.png | Displays training and validation accuracy |
| loss_curve.png | Displays training and validation loss |
| confusion_matrix.png | Shows classification performance by class |
| class_distribution.png | Displays the distribution of bean categories |
| correlation_matrix.png | Shows relationships between numerical features |
| feature_distributions.png | Displays numerical feature distributions |
| validation_accuracy_comparison.png | Compares validation accuracy |
| validation_loss_comparison.png | Compares validation loss |
| validation_metrics_comparison.png | Compares model evaluation metrics |

### 12.4 Generated CSV Files

| File | Description |
|---|---|
| Final_Test_Results.csv | Final selected model evaluation |
| Validation_Model_Comparison.csv | Comparison of the five experiments |
| Class_Labels.csv | Encoded class label information |
| Class_Performance.csv | Class-level performance metrics |
| Per_Class_Accuracy.csv | Accuracy for individual bean categories |
| Training_History.csv | Training and validation history |

The repository also contains saved model and preprocessing parameter files in NPZ format.

## 13. Discussion

The experimental comparison investigates how different neural network configurations affect classification performance.

The baseline SGD model provides a reference point for evaluating other configurations. The deeper Momentum model investigates the influence of additional hidden layers and momentum optimisation.

The dropout experiment evaluates whether randomly deactivating hidden neurons helps improve generalisation. Model 3 was selected as the best model based on the validation comparison.

The Sigmoid experiment provides a comparison with ReLU and demonstrates how activation functions can influence learning behaviour. The final experiment investigates the effect of learning-rate decay.

The selected model achieved 92.57% test accuracy, indicating that the NumPy-based neural network was able to classify the majority of the unseen dry bean samples correctly.


## 14. Limitations

Although the implementation provides a useful approach to multi-class classification, some limitations remain:

- The dataset contains numerical measurements rather than raw bean images.
- Model performance depends on the selected architecture and hyperparameters.
- Neural networks implemented from scratch require careful gradient calculations.
- Some bean varieties may be more difficult to distinguish than others.
- Further experimentation could investigate additional architectures and regularisation configurations.

## 15. Conclusion and Future Improvements

This project demonstrates the development of a multi-layer neural network from scratch using Python and NumPy for Dry Bean classification.

The implementation covers the main stages of neural network development, including data preprocessing, activation functions, forward propagation, backpropagation, inverted dropout and optimisation algorithms.

Five experimental configurations were evaluated to investigate how architecture, activation functions, optimisers, dropout and learning-rate decay influence classification performance.

The selected Dropout Momentum model achieved approximately 92.57% test accuracy.

Future improvements could include testing additional network architectures, exploring different dropout probabilities, experimenting with alternative learning rates and comparing the NumPy implementation with established machine learning frameworks.

## 16. Project Structure

The repository is organised as follows:

```text
Dry-Bean-Neural-Network/
│
├── Dry_Bean_Neural_Network.ipynb
│
├── README.md
│
└── results/
    ├── .gitkeep
    ├── accuracy_curve.png
    ├── loss_curve.png
    ├── confusion_matrix.png
    ├── class_distribution.png
    ├── correlation_matrix.png
    ├── feature_distributions.png
    ├── validation_accuracy_comparison.png
    ├── validation_loss_comparison.png
    ├── validation_metrics_comparison.png
    ├── Class_Labels.csv
    ├── Class_Performance.csv
    ├── Final_Test_Results.csv
    ├── Per_Class_Accuracy.csv
    ├── Training_History.csv
    ├── Validation_Model_Comparison.csv
    ├── Dry_Bean_Best_Model_Parameters.npz
    ├── Dry_Bean_Preprocessing_Parameters.npz
    ├── best_model_parameters.npz
    └── scaler_parameters.npz
```

The results directory contains generated visualisations, evaluation tables and saved model parameters.

## 17. Technologies and Libraries

The project uses the following technologies:

- **Python:** Main programming language.
- **NumPy:** Numerical calculations and implementation of the neural network, including forward propagation, backpropagation and parameter updates.
- **Pandas:** Dataset loading and data manipulation.
- **Matplotlib:** Visualisation of training and evaluation results.
- **Seaborn:** Statistical data visualisation.
- **Scikit-learn:** Data splitting, feature scaling and evaluation utilities.
- **Google Colab:** Cloud-based notebook development and execution.
- **Git and GitHub:** Version control, commit history and project collaboration.

The neural network training process and parameter updates are implemented using NumPy rather than a deep learning framework. Scikit-learn is used only for supporting data-processing and evaluation tasks.

The neural network training and parameter updates are implemented using NumPy rather than a deep learning framework.

## 18. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/tharun2098/Dry-Bean-Neural-Network.git
```

### Step 2: Open the Notebook

Open `Dry_Bean_Neural_Network.ipynb` using Google Colab or Jupyter Notebook.

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn openpyxl
```

### Step 4: Upload the Dataset

Download the Dry Bean Dataset from the UCI Machine Learning Repository and upload its original ZIP archive when requested by the notebook.

### Step 5: Run the Notebook

Execute the notebook. It performs preprocessing, model training, validation, model selection and final evaluation.

### Step 6: Review the Results

The generated graphs, evaluation tables and saved model parameters are stored in the results directory.

## 19. Version Control and GitHub

GitHub is used to maintain the project source code, documentation, generated results and development history.

The repository records changes made during development through Git commits. This provides a history of implementation, corrections and improvements.

**GitHub repository:**

https://github.com/tharun2098/Dry-Bean-Neural-Network

The repository is publicly accessible. The project notebook and README document the implementation and experimental methodology.

## 20. References

1. UCI Machine Learning Repository (n.d.) *Dry Bean Dataset*. Available at: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

2. Goodfellow, I., Bengio, Y. and Courville, A. (2016) *Deep Learning*. MIT Press. Available at: https://www.deeplearningbook.org/

3. Kingma, D.P. and Ba, J. (2015) 'Adam: A method for stochastic optimization'. *International Conference on Learning Representations*.

4. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: A simple way to prevent neural networks from overfitting'. *Journal of Machine Learning Research*, 15, pp. 1929–1958.

5. NumPy Developers (n.d.) *NumPy Documentation*. Available at: https://numpy.org/doc/

6. Scikit-learn Developers (n.d.) *Scikit-learn Documentation*. Available at: https://scikit-learn.org/stable/
