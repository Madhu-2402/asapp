# ✈ Airline Support Bot (Intent Classifier)

A Flask-based chatbot that classifies airline-related customer queries into predefined intents, detects ambiguity, and supports feedback-driven retraining.

---

## 🚀 Features

- *Intent Classification*  
  Predicts user queries such as Flight Status, Meal Preference, Missing Bag, etc.

- *Ambiguity Detection*  
  Prompts users for confirmation when confidence is low or intent is unclear.

- *Top-K Predictions*  
  Displays the top 5 predicted intents with confidence scores.

- *Feedback Loop*  
  Users can mark predictions as correct or incorrect. Retraining is triggered only when needed.

- *Auto-Assignment*  
  Common keywords automatically map to known intents.

- *Fresh Start Option*  
  Clear feedback history to demonstrate retraining from scratch.

---

## 🧠 Supported Intents

- Cancel Trip  
- Cancellation Policy  
- Carry On Luggage Faq  
- Change Flight  
- Check In Luggage Faq  
- Complaints  
- Damaged Bag  
- Discounts  
- Fare Check  
- Flight Status  
- Flights Info  
- Insurance  
- Medical Policy  
- Missing Bag  
- Meal Preference  
- Pet Travel  
- Prohibited Items Faq  
- Seat Availability  
- Sports Music Gear  

New intents can be added easily as needed.

---

## 📁 Project Structure

ASAPP/
├── app.py
├── check_columns.py
├── evaluate_model.py
├── feed_back_csv.py
├── model_utils.py
├── train.py
├── README.md
├── requirements.txt
│
├── _pycache_/
│
├── data/
│   ├── airline_customer_reviews.csv
│   ├── feedback.csv
│   ├── synthetic_data_1000.csv
│   └── test_data.csv
│
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── reports/
│   ├── static/
│   │   ├── flight.jpg
│   │   ├── flight1.webp
│   │   └── main.js
│   ├── styles.css
│   └── templates/
│       └── index.html
│
├── utils/
│   ├── constants.py
│   └── _pycache_/
│
└── venv/
    ├── Include/
    ├── Lib/
    ├── Scripts/
    └── pyvenv.cfg

---

## ⚙ Installation

```bash
cd ASAPP
pip install -r requirements.txt
python app.py