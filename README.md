# NLP Homework 1: Language Modeling with N-grams and Neural Networks

This repository contains the implementation and evaluation of **probabilistic** and **neural language models** for the first homework assignment of the **Natural Language Processing (Spring 2025)** course at **Amirkabir University of Technology**.

The project explores classical **n-gram language models** (with smoothing) and compares them against **Feed-Forward Neural Network (FFNN)-based language models** trained with pretrained **Word2Vec embeddings**. The models are evaluated on the **Reuters news dataset** using **perplexity** and **next-word prediction tasks**.

---

## 📌 Features

### 1. Probabilistic Language Modeling
- Implemented **unigram, bigram, and trigram models**.  
- Applied **Dirichlet (additive) smoothing** and **Kneser-Ney smoothing with backoff**.  
- Conducted **parameter tuning** to minimize perplexity.  
- Best model: **Trigram with Kneser-Ney smoothing** (test perplexity: **107.80**).  
- Model persistence with serialized `.pkl` files and metadata.  

### 2. Feed-Forward Neural Language Modeling
- Built **FFNN-based models** using:
  - Pretrained **Google News Word2Vec embeddings** (300-dim).
  - Hidden layer (512-dim, GELU activation).
  - **Dropout (0.3)** for regularization.
  - **AdamW optimizer** with LR scheduler + early stopping.
- Best model: **FFNN Trigram** (test perplexity: **136.09**).  
- Results show **probabilistic models outperform FFNNs** on small corpora.  

### 3. Next-Word Prediction
- Compared predictions from both **probabilistic** and **FFNN models**.  
- Probabilistic models → **syntax-aware, frequency-driven completions**.  
- FFNN models → **semantically grounded, flexible completions** (via embeddings).  
- Evaluation included:
  - **Qualitative comparison** of generated words.  
  - **Quantitative analysis** of prediction distributions.  
  - **Prediction agreement analysis** between models.  
  - Optional **full-sentence generation**.  

---

## 📊 Results Summary

| Model               | Validation Perplexity | Test Perplexity |
|----------------------|------------------------|-----------------|
| Unigram (Dirichlet) | 865.06                 | 872.46          |
| Bigram (Kneser-Ney) | 166.09                 | 166.49          |
| **Trigram (Kneser-Ney)** | **108.93**              | **107.80**      |
| FFNN Unigram        | 242.80                 | 240.07          |
| FFNN Bigram         | 151.77                 | 150.54          |
| **FFNN Trigram**    | **134.90**              | **136.09**      |

- **Best probabilistic model:** Trigram + Kneser-Ney (lowest perplexity).  
- **Best neural model:** FFNN Trigram (competitive, but weaker than probabilistic).  

---

## 🗂 Repository Structure

```

.
├── notebooks/            # Jupyter Notebooks for each experiment
│   ├── s1.ipynb          # Probabilistic unigram/bigram/trigram models
│   ├── s2.ipynb          # Kneser-Ney models (with/without backoff)
│   ├── s3.ipynb          # FFNN-based language models
│   └── next\_word.ipynb   # Next-word prediction experiments
├── data/                 # Reuters dataset (train/val/test splits)
├── saved\_models/         # Serialized models & metadata
│   ├── s2/trigram\_model.pkl
│   ├── s2/best\_model\_info.json
│   ├── s3/best\_ffnn\_model.pt
│   └── s3/vocab.json
├── sample.csv            # Sample inputs for next-word prediction
└── report\_eng.pdf        # Detailed project report

````

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.10+
- PyTorch
- Gensim (for Word2Vec embeddings)
- Numpy, Pandas, Matplotlib

### Setup
```bash
git clone https://github.com/your-username/nlp-hw1-language-modeling.git
cd nlp-hw1-language-modeling
pip install -r requirements.txt
````

### Run Experiments

```bash
# Train probabilistic models
jupyter notebook notebooks/s1.ipynb

# Train Kneser-Ney models
jupyter notebook notebooks/s2.ipynb

# Train FFNN models
jupyter notebook notebooks/s3.ipynb

# Run next-word prediction
jupyter notebook notebooks/next_word.ipynb
```

---

## 📚 Key Takeaways

* **Probabilistic models remain strong baselines** in small-data regimes.
* **Neural models with embeddings** improve semantic generalization but may require **larger datasets or deeper architectures**.
* **Future work:** transformer-based models, hybrid probabilistic-neural approaches, and improved embedding strategies.

---

## ✍️ Author

**Mohammad Javad Najafi**
NLP Course – Spring 2025
Amirkabir University of Technology
Instructor: **Dr. Momtazi**

---

## 📄 License

This repository is released under the MIT License.

