# Used Cars Price Prediction

    pip install -r requirements.txt
    python src/train.py
    streamlit run app/main.py

`src/train.py` runs the four notebooks and writes the models and metrics to `app/models/`.
Linear Regression predicts a price; SVM, KNN and Decision Tree predict Cheap or Expensive.
