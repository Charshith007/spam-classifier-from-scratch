# Spam Classifier From Scratch

A machine learning model that detects spam messages — built from scratch using scikit-learn, no APIs needed.

## Why I built this

Before jumping into LLMs and fancy AI tools, I wanted to understand how machine learning actually works at a fundamental level.
This project taught me how text gets converted into numbers, how models train on data, and how to evaluate and save a model for reuse.

## How it works

1. Raw messages are converted into numerical vectors using TF-IDF
2. A Naive Bayes classifier trains on labelled spam/ham examples
3. The trained model is saved and reloaded for predictions
4. New messages are classified with a confidence score

## Tech Stack

- Python
- scikit-learn — TF-IDF vectorizer + Naive Bayes classifier
- pandas — data loading
- joblib — model saving and loading

## Setup

```bash
git clone https://github.com/Charshith007/spam-classifier-from-scratch
cd spam-classifier-from-scratch
pip install -r requirements.txt