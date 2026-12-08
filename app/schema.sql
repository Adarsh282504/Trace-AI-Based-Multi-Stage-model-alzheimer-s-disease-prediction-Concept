CREATE TABLE IF NOT EXISTS patients (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT NOT NULL UNIQUE,
    full_name     TEXT NOT NULL,
    age           INTEGER NOT NULL CHECK (age BETWEEN 18 AND 120),
    sex           TEXT NOT NULL CHECK (sex IN ('male', 'female', 'undisclosed')),
    consent_given INTEGER NOT NULL CHECK (consent_given = 1),
    consent_text_version TEXT NOT NULL,
    consent_at    TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    created_by    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assessments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    stage         INTEGER NOT NULL CHECK (stage BETWEEN 1 AND 3),
    status        TEXT NOT NULL DEFAULT 'completed',
    inputs_json   TEXT NOT NULL,
    score         REAL NOT NULL,
    band          TEXT NOT NULL CHECK (band IN ('below', 'borderline', 'above')),
    n_filled      INTEGER NOT NULL,
    n_total       INTEGER NOT NULL,
    factors_json  TEXT NOT NULL,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    model_trained_at TEXT NOT NULL,
    model_auc_holdout REAL,
    created_at    TEXT NOT NULL,
    created_by    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assess_patient ON assessments(patient_id, stage, created_at);

CREATE TABLE IF NOT EXISTS audit_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    actor   TEXT NOT NULL,
    action  TEXT NOT NULL,
    target  TEXT
);
