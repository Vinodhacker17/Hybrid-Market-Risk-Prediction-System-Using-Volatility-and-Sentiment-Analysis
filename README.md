# 📊 Hybrid Market Risk Prediction System

An intelligent market risk prediction system for Indian NSE stocks using machine learning.

---

## 📖 About
The Hybrid Market Risk Prediction System is a machine learning application designed to predict next-day market risk levels (Low, Medium, High) for major Indian NSE stocks. By combining historical price volatility features with financial news sentiment analysis, the system translates complex quantitative indicators and market mood into clear, actionable risk assessments. The system was trained extensively on 10 years of historical stock data and 49,408 financial news articles.

---

## 🏗️ System Architecture
<img width="800" alt="system_architecture" src="https://github.com/user-attachments/assets/61f0549a-7505-48b8-958b-3b2b134cfc12" />

---

## ✨ Key Features
* **Dual-Model Predictions:** Leverages both Random Forest and XGBoost architectures, achieving an impressive average accuracy of 87.54% using XGBoost and 83.98% using Random Forest across five major Indian stocks.
* **Sentiment Integration:** Dynamically processes daily financial news text using VADER sentiment signals and TF-IDF features capturing domain-specific financial terminology.
* **SHAP Explainability:** Utilizes SHAP (SHapley Additive exPlanations) to provide transparent and interpretable explanations for each prediction.
* **Interactive Visualization Dashboard:** A Flask-based web application allows users to select stocks, dates, and models to receive risk predictions with real historical news context.

---

## 📸 App Screenshots

| Dashboard Interface | Model Metrics & Performance |
| :---: | :---: |
| <img width="300" alt="homepage" src="https://github.com/user-attachments/assets/8029eab8-bef4-47b3-8483-21b47d9ef85b" /> | <img width="300" alt="performance" src="https://github.com/user-attachments/assets/a568dbcf-40f6-4f7e-bbab-c44e77b85ea2" /> |
| **30-Day Risk History** | **Prediction Result (Random Forest)** |
| <img width="300" alt="history" src="https://github.com/user-attachments/assets/5e3b74e4-13b6-4f19-84b3-ed3318069444" /> | <img width="300" alt="result" src="https://github.com/user-attachments/assets/f6a91894-fcd1-4367-ae2b-ccbafe259022" /> |
| **XGBoost Model Confidence** | **Detailed Stock Performance Table** |
| <img width="300" alt="xgboost" src="https://github.com/user-attachments/assets/944456bb-4dff-4628-babb-57636c54a205" /> | <img width="300" alt="metrics" src="https://github.com/user-attachments/assets/965adde0-7f58-46c4-822d-5a408cc15247" /> |

---

## 💻 Tech Stack
* **Frontend:** HTML5, CSS3, JavaScript (Chart.js)
* **Backend:** Python, Flask
* **Machine Learning & AI:** RandomForest, XGBoost, scikit-learn, SHAP
* **Data Engineering:** pandas, numpy, yfinance, NLTK (VADER)
* **Development Hardware:** MacBook M4, Samsung T7 External SSD

---

## 👥 Project Team
* **Vinod.N** - Lead Developer & Machine Learning Architect
* **Nidhi Patel** - Core Team Member
* **Rudra Pratap Singh** - Core Team Member
* **Prince Kumar Singh** - Core Team Member

**Project Guide:** Ms. Sumana S G, Assistant Professor, School of Computer Applications, Dayananda Sagar University.

---

## ©️ Copyright & Notice
**The Hybrid Market Risk Prediction System is an original project designed and developed by Vinod.N and team at Dayananda Sagar University.**

> **Proprietary Showcase:** This repository serves as a high-level architectural showcase for our academic project. To protect the intellectual property and proprietary configurations of the localized AI pipelines, feature engineering weights, and database schemas, exact installation procedures, source environment variables, and execution scripts have been intentionally omitted.

This project is for educational and portfolio purposes. Unauthorized copying, modification, or distribution of this project's core logic is strictly prohibited.
