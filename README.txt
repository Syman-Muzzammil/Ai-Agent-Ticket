OFFLINE AI TICKET CLASSIFICATION ASSISTANT

1) Open this folder in VS Code.
2) Open the VS Code terminal in this folder.
3) Create a virtual environment (recommended):
      python -m venv .venv
   Windows PowerShell:
      .venv\Scripts\Activate.ps1
   Windows CMD:
      .venv\Scripts\activate.bat
4) Install packages:
      pip install -r requirements.txt
5) Start the local server:
      uvicorn main:app --reload
6) Open this address in your browser:
      http://127.0.0.1:8000

FIRST START
- The app reads support_tickets_100.csv.
- It evaluates on rows marked eval, then trains the final model on all 100 labeled tickets.
- It saves the model in model/trained_model/ticket_classifier.joblib.
- Later starts load the saved model. No internet or cloud API is needed to classify tickets.

RETRAIN
After changing the CSV, restart the server and call POST http://127.0.0.1:8000/api/retrain
(or delete model/trained_model/ticket_classifier.joblib and restart).

IMPORTANT
This is a local machine-learning text classifier (TF-IDF + Logistic Regression), not a generative LLM. The summary is an extractive preview of the ticket text. It predicts among the 10 category labels found in the supplied CSV. With only 8 development examples per class, predictions on unusual tickets may be uncertain. The confidence value is a model score, not a guaranteed probability of correctness.

All processing is local. The first installation of Python packages may require internet access; after installation, normal app use is offline.
