# 📊 Hybrid Market Risk Prediction System

An intelligent market risk prediction system for Indian NSE stocks using machine learning.

---

## 📖 About
The Hybrid Market Risk Prediction System is a machine learning application designed to predict next-day market risk levels (Low, Medium, High) for major Indian NSE stocks. By combining historical price volatility features with financial news sentiment analysis, the system translates complex quantitative indicators and market mood into clear, actionable risk assessments. The system was trained extensively on 10 years of historical stock data and 49,408 financial news articles.

---

## 🏗️ System Architecture
<img width="800" alt="system_architecture" src="YOUR_ARCHITECTURE_IMAGE_LINK_HERE" />

---

## ✨ Key Features
* **Dual-Model Predictions:** Leverages both Random Forest and XGBoost architectures, achieving an impressive average accuracy of 87.54% using XGBoost and 83.98% using Random Forest across five major Indian stocks.
* **Sentiment Integration:** Dynamically processes daily financial news text using VADER sentiment signals and TF-IDF features capturing domain-specific financial terminology.
* **SHAP Explainability:** Utilizes SHAP (SHapley Additive exPlanations) to provide transparent and interpretable explanations for each prediction.
* **Interactive Visualization Dashboard:** A Flask-based web application allows users to select stocks, dates, and models to receive risk predictions with real historical news context.

---

## 📸 App Screenshots

| Performance Comparison | AI Risk Analytics |
|:---:|:---:|
| <img width="300" alt="homepage_comparison" src="IMAGE_LINK_1" /> | <img width="300" alt="risk_prediction_results" src="IMAGE_LINK_2" /> |

| Historical Probability Trends | SHAP Feature Importance |
|:---:|:---:|
| <img width="300" alt="30_day_risk_history" src="IMAGE_LINK_3" /> | <img width="300" alt="shap_explanation_chart" src="IMAGE_LINK_4" /> |

---

## 💻 Tech Stack
* **Frontend:** HTML5, CSS3, JavaScript (Chart.js)
* **Backend:** Python, Flask
* **Machine Learning & AI:** XGBoost, scikit-learn, SHAP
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
