# Dry Bean Classification Using a Multi-Layer Neural Network from Scratch

## 1. Project Overview

This project focuses on developing and evaluating a multi-layer fully connected neural network for classifying different varieties of dry beans. The neural network is implemented from scratch using Python and NumPy, without using deep learning frameworks such as TensorFlow or PyTorch for model construction and training.

The main objective is to understand the internal working principles of neural networks, including forward propagation, activation functions, backpropagation, gradient calculation, optimisation algorithms and regularisation techniques.

The project also investigates how different neural network architectures, activation functions, optimisation methods and dropout configurations influence classification performance.

## 2. Project Objectives

The main objectives are:

- Select and analyse a suitable classification dataset.
- Preprocess numerical data for neural network training.
- Implement Sigmoid, ReLU and Softmax activation functions.
- Implement forward and backward propagation.
- Develop inverted dropout for regularisation.
- Implement Stochastic Gradient Descent (SGD).
- Implement SGD with Momentum.
- Develop a configurable fully connected neural network using object-oriented programming.
- Compare different network architectures and hyperparameters.
- Evaluate model performance using appropriate classification metrics.

## 3. Dataset Description

This project uses the **Dry Bean Dataset**, available from the UCI Machine Learning Repository.

**Dataset source:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

The dataset contains numerical measurements extracted from images of dry beans. Each record represents a bean sample described through geometric and shape-related measurements.

### 3.1 Dataset Information

| Attribute | Description |
|---|---|
| Dataset name | Dry Bean Dataset |
| Source | UCI Machine Learning Repository |
| Original records | 13,611 |
| Input features | 16 |
| Classification classes | 7 |
| Data type | Numerical |
| Problem type | Multi-class classification |

The original dataset contains 13,611 records. Duplicate removal and preprocessing are performed before training.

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

The dataset includes 16 numerical features:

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

These features describe the physical dimensions and geometric characteristics of the beans.

### 3.4 Reason for Dataset Selection

The Dry Bean Dataset was selected because it provides a suitable multi-class classification problem for implementing a neural network from scratch. It contains several numerical features and seven target categories, making it useful for evaluating different network architectures and learning algorithms.

The dataset also provides an opportunity to study how activation functions, optimisation methods and dropout influence classification performance.

## 4. Data Preprocessing

Data preprocessing is an important stage because neural networks are sensitive to the scale and quality of input features.

The following preprocessing operations are performed:

1. **Dataset loading:** The original Excel dataset is extracted and loaded using Python libraries.
2. **Duplicate removal:** Duplicate records are identified and removed to avoid unnecessary repetition.
3. **Feature and target separation:** The 16 numerical input features are separated from the target class.
4. **Label encoding:** The seven bean categories are converted into numerical class labels.
5. **One-hot encoding:** Target labels are converted into one-hot encoded vectors for multi-class classification.
6. **Data splitting:** The dataset is divided into training, validation and testing subsets using stratified splitting.
7. **Feature scaling:** StandardScaler is used to standardise numerical features.

The data is divided into approximately 70% training, 15% validation and 15% testing data.

The scaler is fitted only on the training data and then applied to the validation and testing data. This prevents information leakage from the evaluation datasets.

## 5. Exploratory Data Analysis

Exploratory Data Analysis (EDA) is used to understand the structure and characteristics of the dataset before model development.

The analysis includes:

- Dataset dimensions and feature information.
- Missing-value inspection.
- Duplicate-record inspection.
- Distribution of the seven bean classes.
- Feature distribution visualisations.
- Correlation analysis between numerical features.

Visualisations are generated to identify relationships between the input features and understand the distribution of the different bean varieties.

The correlation matrix also helps identify features that have strong relationships with one another.

## 6. Neural Network Architecture

A fully connected multi-layer neural network is developed using NumPy.

The network consists of:

- An input layer containing 16 input features.
- One or more configurable hidden layers.
- An output layer containing seven neurons, representing the seven bean categories.

The architecture is configurable, allowing the number of hidden layers and neurons to be changed during experimentation.

### 6.1 Forward Propagation

Forward propagation passes the input data through the network to generate predictions.

Each layer performs a weighted calculation followed by an activation function:

\[
Z = XW+b
\]

\[
A=f(Z)
\]

Where:

- X represents the input or previous layer activation.
- W represents the weight matrix.
- b represents the bias.
- f represents the activation function.
- A represents the output activation.

The final layer uses Softmax to generate class probabilities.

### 6.2 Backpropagation

Backpropagation calculates the gradients of the loss function with respect to the network weights and biases.

These gradients are used to update the model parameters and reduce classification error.

The implementation uses the combined Softmax and cross-entropy gradient:

\[
\delta = \frac{P-Y}{m}
\]

Where:

- P represents predicted class probabilities.
- Y represents the one-hot encoded target labels.
- m represents the batch size.

The gradients are propagated backwards through the hidden layers using the appropriate activation derivatives.

## 7. Activation Functions

Three activation functions are implemented.

### 7.1 Sigmoid

The Sigmoid function converts values into a range between zero and one.

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

**Advantages:**
- Produces smooth outputs.
- Useful for understanding activation behaviour.
- Outputs values between zero and one.

**Disadvantages:**
- Can suffer from the vanishing gradient problem.
- May result in slower learning in deeper networks.

### 7.2 ReLU

The Rectified Linear Unit function is defined as:

\[
ReLU(x)=\max(0,x)
\]

**Advantages:**
- Computationally efficient.
- Helps reduce the vanishing gradient problem for positive inputs.
- Commonly used in hidden layers.

**Disadvantages:**
- Some neurons can become inactive when their inputs remain negative.

### 7.3 Softmax

Softmax converts the output layer values into class probabilities.

\[
Softmax(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}
\]

It is suitable for multi-class classification because it produces a probability distribution across the seven bean categories.

The implementation also includes a numerical gradient check to verify the Softmax backward calculation.

## 8. Dropout Regularisation

Inverted dropout is implemented to reduce overfitting during neural network training.

During training, a proportion of hidden-layer neurons are randomly deactivated. The remaining activations are scaled according to the dropout probability.

The inverted dropout operation is:

\[
A_{dropout}=\frac{A\odot M}{1-p}
\]

Where:

- A represents the original activations.
- M represents the randomly generated dropout mask.
- p represents the dropout probability.
- \(\odot\) represents element-wise multiplication.

The same dropout mask is applied during backpropagation to calculate the appropriate gradients.

During testing and prediction, dropout is disabled so the network uses its complete learned architecture.

## 9. Optimisation Algorithms

Two optimisation algorithms are implemented to update the network parameters.

### 9.1 Stochastic Gradient Descent (SGD)

SGD updates weights and biases using the calculated gradients.

\[
W_{new}=W_{old}-\eta dW
\]

Where:

- W represents the weight matrix.
- η represents the learning rate.
- dW represents the weight gradient.

SGD is used as a baseline optimisation method.

### 9.2 SGD with Momentum

Momentum improves gradient-based optimisation by considering previous updates.

\[
v_t=\beta v_{t-1}+(1-\beta)dW_t
\]

\[
W_t=W_{t-1}-\eta v_t
\]

Where:

- \(v_t\) represents the momentum velocity.
- β represents the momentum coefficient.
- η represents the learning rate.
- dW represents the current gradient.

Momentum can help improve convergence and reduce fluctuations during training.

## 10. Experimental Setup

Different configurations are evaluated to investigate the effect of network architecture, activation functions, optimisers, dropout and learning-rate decay.

The experiments include:

| Experiment | Architecture | Activation | Optimiser | Dropout |
|---|---|---|---|---|
| Model 1 | [64] | ReLU | SGD | None |
| Model 2 | [128, 64] | ReLU | Momentum | None |
| Model 3 | [128, 64] | ReLU | Momentum | 0.2 |
| Model 4 | [64] | Sigmoid | Momentum | None |
| Model 5 | [128, 64] | ReLU | Momentum with learning-rate decay | 0.2 |

The experiments use the same training, validation and testing split to support a fair comparison.

The learning rate, momentum coefficient, number of epochs, batch size and other training parameters are configured in the notebook.

The fifth experiment investigates the effect of reducing the learning rate during training.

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

The final test dataset is used to evaluate the selected model's performance on unseen data.

## 12. Results and Performance Evaluation

The model evaluation includes several classification metrics.

### 12.1 Evaluation Metrics

- **Accuracy:** Measures the proportion of correctly classified samples.
- **Precision:** Measures how many positive predictions are correct.
- **Recall:** Measures how many actual class samples are correctly identified.
- **F1-score:** Provides a balance between precision and recall.
- **Confusion matrix:** Shows correct and incorrect predictions for each class.

### 12.2 Generated Results

The notebook generates the following outputs:

| Output | Purpose |
|---|---|
| Validation_Model_Comparison | Compares experimental models |
| Final_Test_Results | Final test evaluation |
| Class_Performance | Class-level precision and recall metrics |
| Per_Class_Accuracy | Accuracy for individual bean categories |
| Training_History | Training and validation history |
| accuracy_curve.png | Accuracy during training |
| loss_curve.png | Loss during training |
| confusion_matrix.png | Classification performance by class |
| class_distribution.png | Distribution of bean categories |
| correlation_matrix.png | Relationships between input features |
| feature_distributions.png | Distribution of numerical features |

The actual numerical results should be taken from the latest completed notebook execution and the corresponding CSV files in the results folder.

## 13. Discussion

The experiments provide an opportunity to understand how different neural network configurations affect classification performance.

The baseline SGD model provides a reference point for evaluating more advanced configurations. The deeper Momentum model investigates whether additional hidden layers and momentum improve learning.

The dropout experiment examines whether randomly deactivating hidden neurons helps reduce overfitting and improve generalisation.

The Sigmoid experiment provides a comparison with ReLU and helps demonstrate the influence of activation functions on neural network training.

Finally, the learning-rate decay experiment investigates whether gradually reducing the learning rate improves convergence.

The best-performing model should be selected using validation performance, while the test results should be used for the final evaluation.

## 14. Limitations

Although the neural network provides a useful implementation of multi-class classification, some limitations remain:

- The dataset contains numerical measurements rather than raw bean images.
- Model performance depends on the selected architecture and hyperparameters.
- Training neural networks from scratch requires careful gradient implementation.
- Some classes may be more difficult to distinguish than others.
- Additional experiments could investigate different network sizes and regularisation settings.

## 15. Conclusion and Future Improvements

This project demonstrates the development of a multi-layer neural network from scratch using Python and NumPy for Dry Bean classification.

The implementation covers the main stages of neural network development, including data preprocessing, activation functions, forward propagation, backpropagation, inverted dropout and optimisation algorithms.

Different network configurations are evaluated to understand how architecture, activation functions, optimisers and regularisation influence classification performance.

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
    ├── Validation_Model_Comparison.csv
    ├── Final_Test_Results.csv
    ├── Class_Performance.csv
    ├── Per_Class_Accuracy.csv
    ├── Training_History.csv
    ├── best_model_parameters.npz
    ├── Dry_Bean_Best_Model_Parameters.npz
    ├── Dry_Bean_Preprocessing_Parameters.npz
    └── scaler_parameters.npz
```

The results folder is populated after the notebook completes successfully. The exact generated filenames should be checked against the latest execution.

## 17. Technologies and Libraries

The project uses the following technologies:

- **Python:** Main programming language.
- **NumPy:** Numerical calculations and neural network implementation.
- **Pandas:** Dataset loading and data manipulation.
- **Matplotlib:** Visualisation of training and evaluation results.
- **Seaborn:** Statistical data visualisation.
- **Scikit-learn:** Data splitting, feature scaling and classification evaluation utilities.
- **Google Colab:** Cloud-based notebook development.
- **Git and GitHub:** Version control and project collaboration.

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

Execute the notebook cells in order. The notebook performs preprocessing, model training, validation, model selection and final evaluation.

### Step 6: Review the Results

The generated graphs, evaluation tables and saved model parameters are stored in the results directory. The notebook also prepares a ZIP archive containing the generated outputs.

## 19. Version Control and GitHub

GitHub is used to maintain the project source code, documentation and development history.

The repository records changes made during development through Git commits.

The repository is available at:

https://github.com/tharun2098/Dry-Bean-Neural-Network

The notebook and README document the implementation and experimental methodology. Further commits should record meaningful improvements, corrections and updates to the project.

## 20. References

1. UCI Machine Learning Repository (n.d.) *Dry Bean Dataset*. Available at: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

2. Goodfellow, I., Bengio, Y. and Courville, A. (2016) *Deep Learning*. MIT Press. Available at: https://www.deeplearningbook.org/

3. Kingma, D.P. and Ba, J. (2015) 'Adam: A method for stochastic optimization'. *International Conference on Learning Representations*.

4. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: A simple way to prevent neural networks from overfitting'. *Journal of Machine Learning Research*, 15, pp. 1929–1958.

5. NumPy Developers (n.d.) *NumPy Documentation*. Available at: https://numpy.org/doc/

6. Scikit-learn Developers (n.d.) *Scikit-learn Documentation*. Available at: https://scikit-learn.org/stable/
