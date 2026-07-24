EMG Fatigue Detection using CNN-TCN
Project Overview
This project develops a Convolutional Neural Network (CNN) combined with a Temporal Convolutional Network (TCN) to detect muscle fatigue from Electromyography (EMG) signals. The goal is to accurately classify EMG signal segments into 'non-fatigue' or 'fatigue' states, providing a robust solution for real-time fatigue monitoring in various applications.

Problem Statement
Muscle fatigue is a critical factor in human performance, impacting athletic training, occupational safety, and rehabilitation. Early and accurate detection of fatigue from EMG signals can prevent injuries, optimize training protocols, and improve ergonomic designs. Traditional methods often rely on handcrafted features and simpler machine learning models, which may lack the ability to capture complex temporal dependencies inherent in EMG data.

Dataset
The project utilizes the All_15sub_Data.mat dataset, containing EMG signals from 15 subjects. Each subject's data consists of raw EMG recordings across multiple channels (8 channels in this case) collected over time. The dataset allows for the study of muscle activity patterns during activities leading to fatigue.

Methodology
1. Data Preprocessing
Windowing: Raw EMG signals were segmented into 200-sample windows with a 50% overlap to capture dynamic changes in muscle activity effectively.
Labeling: Each window was labeled as 'non-fatigue' (0) if it came from the initial 40% of the recording duration, or 'fatigue' (1) if it came from the final 40%. The middle 20% of data was discarded to ensure a clear distinction between fatigue states.
Normalization: The windowed EMG data was normalized using np.max(np.abs(X), axis=(1, 2), keepdims=True) to scale values between -1 and 1, standardizing the input for the neural network.
2. Model Architecture: CNN-TCN
The core of the project is a hybrid deep learning model combining CNN and TCN layers:

CNN Layers: Initial 1D Convolutional layers (Conv1D with 64 and 128 filters, kernel size 5) are used to extract spatial features from each EMG window, capturing local patterns across channels and within the time series.
TCN Blocks: Following the CNN, several Temporal Convolutional Network blocks (tcn_block) are employed. These blocks leverage dilated convolutions (dilation rates of 1, 2, and 4) with causal padding and residual connections. TCNs are particularly effective at modeling long-range dependencies in sequential data, which is crucial for understanding the progression of muscle fatigue.
Output Layers: A GlobalAveragePooling1D layer reduces temporal dimensions, followed by Dense layers with Dropout for classification into 'non-fatigue' or 'fatigue' via a sigmoid activation function.
3. Training & Evaluation Strategy
Train-Test Split: The preprocessed dataset was split into training and testing sets (80% train, 20% test) using train_test_split with stratify=y to maintain class distribution, ensuring an unbiased evaluation.
Model Compilation: The model was compiled using the Adam optimizer with a learning rate of 0.001, binary_crossentropy loss, and accuracy as the primary metric.
Training: The model was trained for 60 epochs with a batch size of 16.
Regularization: ReduceLROnPlateau and EarlyStopping callbacks were used to prevent overfitting and optimize training.
Results
Evaluation on Held-Out Test Set
After training, the model's performance on the unseen X_test dataset (which was 20% of the original data) was evaluated. This provides a realistic measure of the model's generalization capability.

Key Metrics:

Accuracy: 96.86%
Precision: 97.05% (for fatigue class)
Recall: 96.11% (for fatigue class)
F1 Score: 96.58% (for fatigue class)
Sensitivity: 96.11%
Specificity: 97.59%
ROC-AUC: 99.55%
These results demonstrate that the CNN-TCN model achieves high performance in distinguishing between fatigue and non-fatigue states on unseen data.

Evaluation on Full Dataset (for completeness)
Training and evaluating on the entire dataset (X and y) resulted in an exceptionally high accuracy of 99.93%. While this indicates the model's ability to learn the entire dataset effectively, it's important to note that this metric does not reflect generalization to new, unseen data, as the model has already 'seen' all the data during training.

Comparison to Literature
A related published paper reported an accuracy of 87% for EMG fatigue detection. Our model's test accuracy of 96.86% significantly outperforms this benchmark, suggesting the effectiveness of the CNN-TCN architecture and the preprocessing strategy employed in this project.

Visualizations
The notebook includes several visualizations to illustrate the model's performance:

Training vs. Validation Accuracy/Loss Curves: These plots show the model's learning progress and help identify potential overfitting or underfitting.
Confusion Matrix: Provides a detailed breakdown of true positives, true negatives, false positives, and false negatives, offering insights into classification errors.
ROC Curve: Illustrates the trade-off between the true positive rate and false positive rate, with a high AUC score (0.9955) indicating excellent discriminative power.
Technologies Used
Python
NumPy
SciPy (for .mat file loading)
Scikit-learn (for data splitting and metrics)
TensorFlow/Keras (for building and training the deep learning model)
Matplotlib & Seaborn (for data visualization)
How to Run
Clone the Repository:
git clone <your-repo-link>
cd <your-repo-name>
Install Dependencies:
pip install -r requirements.txt
(You can generate requirements.txt using pip freeze > requirements.txt in your Colab environment)
Place Dataset: Ensure the All_15sub_Data.mat file is in the specified path (e.g., /content/All_15sub_Data.mat).
Run Jupyter Notebook: Open and run the .ipynb notebook file sequentially.
Future Work
Investigate different windowing strategies and overlap percentages.
Explore other advanced deep learning architectures, such as transformers.
Test the model on a larger and more diverse dataset.
Implement real-time inference capabilities for practical applications.
