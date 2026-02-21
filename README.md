🧠 Emotion Detection from Text

A Machine Learning + NLP web app that predicts human emotions from text input.
Built using Python, Streamlit, Scikit-learn, NLP, Pandas, NumPy, Matplotlib, and Seaborn.

The model is trained on textual data and deployed as an interactive web application where users can type any sentence and instantly receive the predicted emotion.

🚀 Features
Emotion prediction from user text
Pretrained ML model with TF-IDF vectorization, LogisticRegression, CountVectorizer
Clean Streamlit UI
Data analysis & visualization (Matplotlib & Seaborn)
NLP preprocessing pipeline
Lightweight and fast inference
Easy local deployment # Streamlit web app

🧩 Project Structure
emotion-detector/
│
├── Main_Final.ipynb        # Model training + analysis + plots         
├── App.py                  # Streamlit web app
├── emotion_model.pkl       # Trained ML model
├── tfidf_vectorizer.pkl    # TF-IDF vectorizer
├── emotion_labels.pkl      # Label mapping dictionary
├── train-Copy.txt          # Dependencies
└── README.md               # Project documentation

⚙️ How It Works
Text data is preprocessed using NLP techniques.
Text is converted into numerical features using TF-IDF.
A machine learning classifier is trained on labeled emotions.
Model and vectorizer are saved using joblib.
Streamlit app loads the model and predicts emotion from user input.


