# Task 2 – Intel Image Classification

## Dataset
Intel Image Classification dataset from Kaggle.

Dataset link:
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

## Classes
- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

## Dataset Information
- Total training images: 14,034
- Training images used: 11,227
- Validation images: 2,807
- Separate test images: 3,000
- Number of classes: 6

## Models Implemented
1. Baseline CNN
2. Improved CNN with data augmentation and dropout
3. ResNet18 using transfer learning

## Test Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline CNN | 72.23% | 73.71% | 72.30% | 72.37% |
| Improved CNN | 82.43% | 82.68% | 82.57% | 82.45% |
| ResNet18 | 92.30% | 92.62% | 92.53% | 92.50% |

## Best Model
ResNet18 achieved the highest test accuracy of 92.30%.

## Technologies
- Python
- PyTorch
- Torchvision
- Scikit-learn
- Matplotlib
- Google Colab

## Results
Training graphs, confusion matrix, classification report and model comparison are included in the results folder.
