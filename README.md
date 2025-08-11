# Twitter Sentiment Span Extraction with Explainable AI

## Project Overview
This project fine-tunes transformer-based language models to perform **sentiment span extraction** on tweets.  
Given a tweet and its overall sentiment (positive/negative/neutral), the model predicts the exact span of text that reflects the sentiment.  

In addition, the project integrates **Explainable AI (XAI)** techniques to make model predictions transparent and interpretable.

---

## Key Features
- **Fine-tuned BERT** for span prediction using the [Tweet Sentiment Extraction Dataset](https://www.kaggle.com/competitions/tweet-sentiment-extraction).
- **Custom preprocessing** for character-level indexing and balanced train-test splits.
- **XAI integration**:
  - **LIME** – Highlights influential tokens for prediction.
  - **SHAP** – Computes token-level contribution values.
  - **Attention Visualization** – Displays attention heatmaps directly from the transformer model.
- **Model comparison** between BERT, DistilBERT, and RoBERTa to find the best balance of **accuracy and interpretability**.
- **End-to-end pipeline** including data cleaning, training, evaluation, and explanation generation.

---

## Tech Stack
- **Language:** Python  
- **Libraries:** PyTorch, Transformers (Hugging Face), Pandas, NumPy, Matplotlib, Seaborn  
- **XAI Tools:** LIME, SHAP  
- **Environment:** Jupyter Notebook / Google Colab

---

## Project Structure
Twitter-Sentiment-Span-Extraction-with-Explainable-AI
│── data/ # Dataset files (train.csv, test.csv)
│── notebooks/ # Jupyter notebooks for training & evaluation
│── models/ # Saved model checkpoints
│── explanations/ # XAI output visualizations
│── src/ # Python scripts for preprocessing, training, and inference
│── README.md # Project documentation
│── requirements.txt # Python dependencies
 

---

## Results
- **Exact Match Accuracy:** XX% (BERT best performing)
- XAI analysis revealed that **attention maps** aligned best with human intuition for sentiment-driving spans.
- LIME and SHAP provided complementary token importance insights.

---

## Sample Outputs
### Example Attention Visualization:
![Attention Visualization](explanations/sample_attention.png)

---

## Installation & Usage
1. Clone the repository:
```bash
git clone https://github.com/yourusername/Twitter-Sentiment-Span-Extraction-with-Explainable-AI.git
cd Twitter-Sentiment-Span-Extraction-with-Explainable-AI

2.Install dependencies:
pip install -r requirements.txt

jupyter notebook notebooks/train_and_explain.ipynb



