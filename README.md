Chest X-Ray Pneumonia Detection using CNN and Transfer Learning

Project Description

This project is a deep learning-based medical image classification system designed to detect pneumonia from chest X-ray images.

It classifies images into two categories:
Normal/ Pneumonia

The system combines:

Custom Convolutional Neural Network (CNN)
Transfer Learning using TensorFlow / Keras
Pre-trained model: ResNet152V2
Dataset

The dataset used in this project is from Kaggle Chest X-Ray dataset:

Path:

chest_xray_data/chest_xray
Structure:
Training set:
train/NORMAL
train/PNEUMONIA
Testing set:
test/NORMAL
test/PNEUMONIA
 Data loading:
train_normal = glob.glob(train_path+"/NORMAL/*.jpeg")
train_pneumonia = glob.glob(train_path+"/PNEUMONIA/*.jpeg")
 Model Architectures
🔹 1. Custom CNN Model

A convolutional neural network was built with:

Conv2D layers
Batch Normalization
MaxPooling
Dropout regularization
Fully connected Dense layers
Output:
Binary classification (Sigmoid activation)
🔹 2. Transfer Learning Model

A pretrained ResNet152V2 model was used:

base_model = tf.keras.applications.ResNet152V2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
Architecture:
Frozen convolutional base
Global Average Pooling
Dense layer (128 neurons)
Dropout (0.1)
Output layer (Sigmoid)
 Objective

The main objectives of this project are:

Detect pneumonia from chest X-ray images
Compare CNN vs Transfer Learning performance
Improve medical image classification accuracy
Demonstrate deep learning in healthcare applications
⚙️ Technologies Used
Python 
TensorFlow / Keras
NumPy / Pandas
OpenCV
Matplotlib
Deep Learning (CNN)
Transfer Learning
 Model Summary (CNN)
Conv2D → BatchNorm → MaxPooling → Dropout
Conv2D → MaxPooling → Dropout
Conv2D → Conv2D → BatchNorm → MaxPooling
Flatten → Dense(64) → Dropout → Dense(1)
📈 Output

The model predicts:

🟢 Normal
🔴 Pneumonia
Key Highlights
Real-world medical dataset (Kaggle)
CNN from scratch + Transfer Learning comparison
ResNet152V2 backbone
Binary classification system
