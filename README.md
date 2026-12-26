# Phishing Website Detection System

A Machine Learning and Deep Learning based web application designed to detect phishing websites efficiently using **Logistic Regression**, **Naive Bayes**, and **1D-CNN** models.

## Web Application Preview

### Home Page
![Webpage Screenshot](webpage%20screenshort.png)

### Phishing Detection Result
![Phishing Detection Result](phishing.png)

## Models Used
* **Logistic Regression**
* **Naive Bayes**
* **1D-CNN (Convolutional Neural Network)**

## Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 95.0% | 91.4% | 82.0% | 86.5% |
| **Naive Bayes** | 94.8% | 91.5% | 80.5% | 85.7% |
| **1D-CNN** | 95.1% | 85.8% | 89.4% | 87.6% |

## Performance Comparison
![Performance Comparison](comparison.png)

## Confusion Matrices

### Logistic Regression & Naive Bayes
![Logistic Regression and Naive Bayes Confusion Matrix](lr_nb_cm.png)

### 1D-CNN
![1D-CNN Confusion Matrix](cnn_cm.png)

## Repository Structure
* `Files/` — Contains the Flask web application (`app.py`), frontend (`templates/`), trained models, tokenizer, and vectorizer files.
* `README.md` — Project documentation and visual results.

## How to Run Locally
1. Clone this repository or download the `Files/` folder.
2. Install the required Python libraries (`flask`, `tensorflow`, `scikit-learn`, etc.).
3. Navigate to the `Files/` directory and run:
   ```bash
   python app.py
