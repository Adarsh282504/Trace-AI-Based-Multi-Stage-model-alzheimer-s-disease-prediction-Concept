# TRACE — Multi-Stage Alzheimer's Research Screening System

**A Machine Learning-Based Research Prototype Using Cognitive, Gene Expression & DNA Methylation Data**

TRACE is a multi-stage machine learning research prototype designed to explore Alzheimer's-related screening through independent assessment modules. It integrates cognitive and clinical information, blood gene-expression markers, and DNA methylation markers into a unified patient-management application.

Each patient receives a unique Patient ID, with individual assessment results, model outputs, status, and history maintained independently for every assessment stage.

> **Research Disclaimer:** TRACE is an experimental research prototype, not a medical device or diagnostic system. All three datasets used for model development are simulated. Predictions must not be interpreted as clinical diagnoses or medical advice. Results from different stages are not combined into an overall risk score.

---

## Key Features

- **Multi-Stage ML Architecture:** Independent assessment modules for cognitive, gene-expression, and DNA methylation data.
- **Machine Learning Integration:** Scikit-learn pipelines with Logistic Regression, Random Forest, and Gradient Boosting model comparison.
- **Patient Management:** Unique patient identification, registration, and assessment history.
- **Missing Data Handling:** Median imputation with reporting of missing and imputed fields.
- **Model Evaluation:** Cross-validation, ROC-AUC evaluation, independent cohort testing, and label-shuffle validation.
- **Interactive Dashboard:** Patient records, assessment status, and individual stage results.
- **Flask Backend:** Web application with REST API endpoints.
- **Database Integration:** SQLite-based patient and assessment record management.
- **Role-Based Authentication:** Separate staff and administrator access.
- **Security:** CSRF protection, parameterized SQL queries, login lockout, audit logging, and Content Security Policy.

## System Architecture

TRACE follows a modular architecture consisting of four major components:

1. **Frontend:** HTML, CSS, and JavaScript-based user interface.
2. **Backend:** Flask application responsible for authentication, patient management, and assessment workflows.
3. **Machine Learning Layer:** Independent trained pipelines for each implemented assessment stage.
4. **Database Layer:** SQLite database for patient records and assessment history.

### Assessment Workflow

1. Staff registers a patient and receives a unique Patient ID.
2. The patient can undergo individual assessment stages.
3. Submitted inputs are validated and passed to the corresponding trained ML pipeline.
4. The model generates a research screening score.
5. Results and assessment status are stored against the Patient ID.
6. Previous assessment runs remain available in the patient's history.

---

## Machine Learning Modules

| Stage | Assessment Type | Input Features | Held-out AUC |
|---|---|---:|---:|
| Stage 1 | Cognitive & Clinical | 15 | **0.94** |
| Stage 2 | Blood Gene Expression | 18 | **0.77** |
| Stage 3 | DNA Methylation | 18 | **0.88** |
| Stage 4 | MRI Imaging | Not implemented | — |

### Stage 1 — Cognitive & Clinical Assessment

- Dataset: `dataset1.csv`
- Total records: 2,149 patients.
- Input features: 15.
- Evaluation: Stratified 80/20 hold-out split.
- Important predictors include MMSE, Functional Assessment, ADL, Memory Complaints, and Behavioral Problems.
- Held-out AUC: **0.94**.

### Stage 2 — Blood Gene Expression Assessment

- Datasets: `stage2_synthetic_cohortA.csv` and `stage2_synthetic_cohortB.csv`.
- Input features: 16 gene-expression markers, age, and sex.
- Training: Cohort A.
- Independent testing: Cohort B.
- Held-out AUC: **0.77**.
- Age-and-sex baseline AUC: 0.62.

### Stage 3 — DNA Methylation Assessment

- Datasets: `stage3_synthetic_cohortA.csv` and `stage3_synthetic_cohortB.csv`.
- Input features: 16 CpG sites, age, and sex.
- M-value conversion and feature selection are integrated into the ML pipeline.
- Training: Cohort A.
- Independent testing: Cohort B.
- Held-out AUC: **0.88**.
- Reverse cohort validation (B to A): AUC 0.87.

### Stage 4 — MRI Assessment

MRI assessment is not implemented because no imaging dataset was supplied. The application explicitly displays this stage as unavailable rather than generating artificial predictions.

---

## Machine Learning Methodology

The project follows a leakage-conscious model development workflow.

**1. Data Preprocessing**
- Missing-value handling using median imputation.
- Feature scaling.
- M-value conversion for methylation data.

**2. Feature Selection**
- Correlation-based feature ranking.
- Maximum pairwise correlation threshold of 0.85.
- Maximum 18 inputs per model.

**3. Model Development**

Three model families are compared:
- Logistic Regression
- Random Forest
- Gradient Boosting

**4. Model Evaluation**
- Cross-validation AUC.
- Stratified hold-out evaluation for Stage 1.
- Independent cohort testing for Stages 2 and 3.
- Label-shuffle validation to check for leakage.
- Missing-field performance evaluation.

Preprocessing and feature selection are integrated into Scikit-learn pipelines and fitted within cross-validation folds.

Detailed evaluation results, ROC curves, correlation figures, and metrics are available in `docs/MODEL_REPORTS.md`.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Model Evaluation | ROC-AUC, Cross-Validation |
| Security | CSRF, CSP, Environment Variables |
| Testing | Python Unittest |

---

## Project Structure

```text
collegeproject/
│
├── app/
│   ├── blueprints/
│   │   ├── auth/
│   │   ├── dashboard/
│   │   ├── patients/
│   │   ├── assess/
│   │   ├── admin/
│   │   └── api/
│   ├── services/
│   ├── templates/
│   ├── static/
│   ├── db.py
│   ├── schema.sql
│   ├── security.py
│   └── config.py
│
├── ml/
│   ├── common.py
│   ├── stage1_cognitive.py
│   ├── stage2_blood.py
│   ├── stage3_methylation.py
│   ├── train_all.py
│   ├── check_models.py
│   ├── models/
│   └── reports/
│
├── data/
│   ├── raw/
│   └── reference/
│
├── scripts/
│   └── init_env.py
│
├── tests/
├── docs/
├── instance/
│
├── run.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation & Setup

### Prerequisites

- Python 3.10–3.13
- Git
- Windows, Linux, or macOS

### Step 1 — Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd collegeproject
```

Replace `YOUR_REPOSITORY_URL` with your GitHub repository URL.

### Step 2 — Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Generate Environment Configuration

Run the environment initialization script:

```bash
python scripts/init_env.py
```

This generates a local `.env` file containing the application's environment configuration and randomly generated administrator and staff credentials.

**Important:**
- Keep `.env` private.
- Never upload `.env` to GitHub.
- Use `.env.example` as a reference for required environment variables.
- Store generated login credentials securely.

### Step 5 — Verify Trained Models

Pre-trained model files are stored in:

```text
ml/models/
```

If compatible model files are available, the application can use them directly.

If models are missing or need retraining, execute:

```bash
python -m ml.train_all
```

This trains all implemented assessment stages and generates model reports.

### Step 6 — Run the Application

Start the Flask application:

```bash
python run.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

Sign in using the staff or admin credentials generated during environment initialization.

---

## Model Training Commands

Train all assessment models:

```bash
python -m ml.train_all
```

Train an individual stage:

```bash
python -m ml.stage1_cognitive
```

```bash
python -m ml.stage2_blood
```

```bash
python -m ml.stage3_methylation
```

Validate trained models:

```bash
python -m ml.check_models
```

---

## Testing

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

Refer to `docs/TESTING.md` for additional testing details.

---

## API Endpoints

The application provides REST-style endpoints protected by authentication and CSRF validation.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Application health |
| GET | `/api/csrf` | Retrieve CSRF token |
| GET | `/api/models` | Model information |
| GET | `/api/patients?q=` | Search patients |
| POST | `/api/patients` | Register patient |
| GET | `/api/patients/<id>` | Retrieve patient details |
| POST | `/api/patients/<id>/stages/1` | Run Stage 1 |
| POST | `/api/patients/<id>/stages/2` | Run Stage 2 |
| POST | `/api/patients/<id>/stages/3` | Run Stage 3 |

POST requests require the appropriate CSRF token.

---

## Security & Privacy

- Environment-based credentials.
- Separate staff and administrator roles.
- CSRF protection for POST requests.
- Parameterized SQL queries.
- Login lockout after repeated failed attempts.
- Strict Content Security Policy.
- No-store caching for sensitive pages.
- Audit logging.
- CSV export without patient names.
- Administrative deletion with cascading result deletion.

**Do not enter real patient data.** Review `docs/DEPLOYMENT.md` for additional security and deployment considerations.

---

## Research Limitations

- All supplied training datasets are simulated.
- Model performance does not establish clinical validity.
- Stage 2 demonstrates comparatively weaker predictive performance.
- Stage 3's screening threshold does not transfer perfectly between cohorts.
- Stage 1 performance is driven primarily by a small subset of clinical and cognitive variables.
- MRI-based assessment has not been implemented.
- Screening thresholds and borderline bands are experimental UI conventions.
- No combined overall risk score is generated.

---

## Future Scope

- MRI-based assessment using suitable imaging datasets.
- External validation using appropriately sourced real-world research cohorts.
- Improved model calibration and threshold validation.
- Explainable AI visualizations.
- Expansion of the modular multi-stage assessment architecture.

## Documentation

- `docs/MODEL_REPORTS.md` — Model evaluation, metrics, and performance analysis.
- `docs/TESTING.md` — Testing instructions.
- `docs/DEPLOYMENT.md` — Security and deployment considerations.

---

**TRACE — Multi-Stage Alzheimer's Research Screening System**

*Developed using Python, Flask, Scikit-learn, and Machine Learning.*

> **IMPORTANT DISCLAIMER — FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY**
>
> TRACE is strictly an academic and research-oriented machine learning prototype. It is **NOT intended for medical purposes, clinical diagnosis, disease prediction, treatment recommendations, or healthcare decision-making.**
>
> This application must not be used as a substitute for professional medical advice, diagnosis, or treatment. All datasets used in this project are simulated, and the model outputs are experimental research results without clinical validation.
>
> **This project is developed solely for educational, research, and machine learning demonstration purposes.**

## Demo Login Credentials

Use the following credentials to explore the application locally.

STAFF_PASSWORD=ZC0Js9mlXiBe

**Note:** These are demonstration credentials only.
Do not use real patient information or sensitive personal data.