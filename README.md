# AI-Powered Ticket Classification Assistant

A full-stack customer support ticket classification web application built with **HTML, CSS, JavaScript, Python, FastAPI and Scikit-learn**. It uses the supplied 100 labeled tickets across 10 categories.

## Features

- Responsive HTML/CSS/JavaScript frontend.
- Python FastAPI backend and REST endpoints.
- Local TF-IDF + Logistic Regression classifier (no paid API required).
- Optional LLM mode using an OpenAI-compatible API.
- Prompt engineering: V1 basic prompt and V2 detailed prompt with category definitions, guardrails and few-shot examples.
- Pydantic validation of LLM structured responses.
- Evaluation on the supplied held-out `eval` split.
- Accuracy, precision, recall, F1-score and confusion matrix data.
- Swagger API documentation.

## Dataset

The supplied dataset contains 100 labeled records:
- 80 `dev` records used for model training and few-shot examples.
- 20 `eval` records reserved for evaluation.
- 10 categories, with 10 tickets per category.

The application does not randomly reshuffle the supplied split. Do not use evaluation records in training or prompt examples.

## Project structure

```text
AI_Ticket_Classification_Assistant/
├── data/
│   └── support_tickets_100.csv
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── app.js
├── artifacts/
├── config.py
├── schemas.py
├── prompts.py
├── ml_model.py
├── llm_service.py
├── main.py
├── evaluate.py
├── requirements.txt
├── .env.example
└── README.md
```

## Run in VS Code (Windows)

### 1. Install Python

Install Python 3.10 or newer and VS Code. In VS Code, open this entire project folder.

### 2. Create a virtual environment

Open Terminal → New Terminal:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt terminal:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run model evaluation

```bash
python evaluate.py
```

This trains on the 80 `dev` tickets and evaluates on the 20 `eval` tickets. It writes:
- `artifacts/evaluation_results.json`
- `artifacts/evaluation_predictions.csv`

Record the actual metrics printed by your run; do not claim a target accuracy without measurement.

### 5. Start the application

```bash
uvicorn main:app --reload
```

Open the web application:
http://127.0.0.1:8000

API documentation:
http://127.0.0.1:8000/docs

The app starts in local mode by default. The local classifier does not need an API key.

## Enable live LLM mode (optional)

1. Copy `.env.example` to `.env`.
2. Set `OPENAI_API_KEY` to your own API key.
3. Set `LLM_MODEL` to a model available to your account.
4. Keep `.env` private; it is excluded by `.gitignore`.
5. In the web interface, select **Live LLM**.

Example `.env`:

```env
LLM_MODE=local
OPENAI_API_KEY=your_api_key_here
LLM_MODEL=gpt-4o-mini
OPENAI_BASE_URL=
```

Live mode requires provider API access and may incur charges. Never upload `.env` or an API key to GitHub.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web application |
| GET | `/api/health` | Backend status |
| GET | `/api/categories` | List categories |
| POST | `/api/classify` | Classify one ticket |
| GET | `/api/evaluate` | Evaluate local ML model |
| GET | `/docs` | Interactive API documentation |

Example POST body:

```json
{
  "ticket": "My package has not arrived and tracking has not updated.",
  "prompt_version": "v2",
  "mode": "local"
}
```

## Prompt engineering

- V1: direct instruction and allowed category list.
- V2: category definitions, factuality constraints, prompt-injection resistance and few-shot examples from the development split.

The local ML classifier is independent of LLM prompts. Prompt versions affect the live LLM mode, not local model predictions. To compare V1 and V2 fairly, run both against the same held-out evaluation tickets in live mode and calculate the same metrics.

## Evaluation notes

The evaluation set has only 20 tickets (two per category). This is a small educational test set; precision, recall and F1 can vary substantially with one changed prediction. Collect more independently labeled examples before making production claims. Local confidence is the classifier's maximum class probability and is not necessarily calibrated. Live LLM confidence is self-reported by the model.

## Push to GitHub

Create a new empty repository on GitHub. In the VS Code terminal, from this project folder:

```bash
git init
git add .
git commit -m "Build AI ticket classification assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/AI-Ticket-Classification-Assistant.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use your actual repository URL.

Before pushing, check that `.env` is not staged:

```bash
git status
```

## Suggested GitHub repository description

AI-powered customer support ticket classification using FastAPI, HTML/CSS/JavaScript, Scikit-learn and optional LLM prompt engineering. Includes a 100-ticket, 10-category dataset and held-out model evaluation.
