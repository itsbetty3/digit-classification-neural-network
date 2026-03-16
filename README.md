# Two-Layer Neural Network from Scratch

Implementation of a multi-layer neural network from scratch using NumPy for image classification on the Fashion-MNIST dataset.

This project demonstrates how neural networks are trained internally without using deep learning frameworks such as TensorFlow or PyTorch.

---

## Project Overview

This project implements a neural network with one hidden layer using the **Backpropagation algorithm**.

All key components of the training pipeline are implemented manually, including:

- Forward propagation
- Backpropagation
- ReLU activation
- Softmax activation
- Cross-Entropy loss
- Mini-batch gradient descent

The model is trained to classify four categories from the Fashion-MNIST dataset.

Target classes:

- 0 → T-shirt / Top
- 3 → Dress
- 8 → Bag
- 9 → Ankle boot

---

## Model Architecture

Neural Network Structure:

```
Input Layer (784)
        │
        ▼
Hidden Layer (ReLU)
        │
        ▼
Output Layer (Softmax)
```

Example configuration used in this project:

```
Input: 784 neurons
Hidden layer: 8 neurons
Output layer: 4 neurons
```

---

## Training Details

Dataset: Fashion-MNIST (subset)

Training samples: 16,000  
Test samples: 4,000  

Training / validation split:

```
80% training
20% validation
```

Training method:

- Mini-Batch Gradient Descent
- Batch size: 32
- Maximum epochs: 300
- Learning rate: 0.0003

Loss function:

Cross-Entropy Loss

Evaluation metrics:

- Training Accuracy
- Validation Accuracy

---

## Features

✔ Implemented multi-layer neural network from scratch  
✔ Manual forward propagation  
✔ Manual backpropagation implementation  
✔ ReLU activation function  
✔ Softmax output layer  
✔ Cross-entropy loss calculation  
✔ Mini-batch gradient descent training  
✔ Training / validation loss visualization  

---

## Output

The program outputs:

- Network architecture
- Hyperparameters
- Training accuracy
- Validation accuracy
- Predictions for the test dataset

Example output:

```
Layers: 3
Layer0: 784
Layer1: 8
Layer2: 4
Max Epoch: 300
Learning Rate: 0.0003
Mini Batch size: 32
Train accuracy: 88.52%
Validation accuracy: 87.31%
```

A loss curve is also generated:

![Loss Curve](output.png)

---

## Project Structure

```
.
├── main.py
├── train.csv
├── test.csv
├── test_output.txt
├── output.png
└── README.md
```

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib

---

## Learning Objectives

- Understand how backpropagation updates neural network parameters
- Implement neural networks without deep learning frameworks
- Explore the effects of hyperparameters on model performance
  
