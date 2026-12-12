\# Phishing Email Detector



A machine learning classifier that labels emails as phishing or safe, built with Python and scikit-learn.



\## Results

\- Dataset: Phishing Email Detection (Kaggle), 17,536 emails after cleaning

\- Best model: Logistic Regression with TF-IDF features

\- Phishing F1: 0.966 on a held-out test set of 3,508 emails



| Model | Phishing F1 |

|---|---|

| Logistic Regression | 0.966 |

| Random Forest | 0.960 |

| Naive Bayes | 0.952 |



\## Demo

!\[Demo](demo.png)



\## Error analysis

The best model missed 49 phishing emails. Most were very short messages, spam with no typical phishing vocabulary, gibberish, or samples whose labels look like spam rather than credential phishing.



In manual testing, the model correctly flagged an obvious "URGENT... verify your password" email (90% confidence) but classified a polished IT-support credential request as Safe (61% confidence). This shows the model learned spam-style vocabulary from older data and would need modern, well-written phishing samples to generalize.



\## Future improvements

\- Train on a newer dataset that includes spear-phishing and business email compromise

\- Add features beyond text: sender domain, URL patterns, and header checks

\- Try a transformer model (for example DistilBERT) for better context understanding

\- Tune the decision threshold to favor recall over precision



\## How to run

1\. Download "Phishing Email Detection" from Kaggle and save it as `emails.csv` in this folder.

2\. `pip install pandas scikit-learn joblib`

3\. `python train.py` compares three models.

4\. `python save\_model.py` saves the trained model.

5\. `python predict.py` opens the interactive demo.



\## Tech

Python, pandas, scikit-learn, TF-IDF, Logistic Regression, Random Forest, Naive Bayes

