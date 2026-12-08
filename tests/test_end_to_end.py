"""End-to-end checks. Run:  python -m unittest discover -s tests -v   (no extra packages needed)."""
import json
import os
import re
import sqlite3
import tempfile
import unittest

import numpy as np
import pandas as pd

from app import create_app
from app.services import model_service as ms
from ml.common import RAW_DIR


def token(html):
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app({"TESTING": True, "DATABASE": os.path.join(self.tmp.name, "t.db"),
                               "SECRET_KEY": "test", "STAFF_PASSWORD": "staff-pass", "ADMIN_PASSWORD": "admin-pass"})
        self.c = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def login(self, user="staff", pw=None, client=None):
        c = client or self.c
        tok = token(c.get("/login").text)
        return c.post("/login", data={"username": user, "password": pw or f"{user}-pass", "csrf_token": tok})

    def post(self, url, data, client=None):
        c = client or self.c
        page = c.get("/patients/new").text  # any page carrying a token
        return c.post(url, data={**data, "csrf_token": token(page)})

    def register(self, name="Test Patient", age=72, sex="female"):
        self.login()
        r = self.post("/patients/new", {"full_name": name, "age": age, "sex": sex, "consent": "1"})
        self.assertEqual(r.status_code, 302, r.text[:300])
        return r.headers["Location"].rsplit("/", 1)[-1]


class TestAccess(Base):
    def test_requires_login(self):
        self.assertEqual(self.c.get("/").status_code, 302)
        self.assertEqual(self.c.get("/api/patients").status_code, 401)

    def test_bad_password_and_lockout(self):
        for _ in range(5):
            r = self.login(pw="wrong")
            self.assertIn("do not match", r.text)
        self.assertIn("Too many", self.login(pw="wrong").text)

    def test_csrf_rejected(self):
        self.login()
        r = self.c.post("/patients/new", data={"full_name": "X Y", "age": 70, "sex": "male", "consent": "1"})
        self.assertEqual(r.status_code, 400)

    def test_admin_gate(self):
        self.login("staff")
        self.assertEqual(self.c.get("/admin/").status_code, 403)
        c2 = self.app.test_client()
        self.login("admin", client=c2)
        self.assertEqual(c2.get("/admin/").status_code, 200)

    def test_security_headers(self):
        r = self.c.get("/login")
        self.assertIn("default-src 'self'", r.headers["Content-Security-Policy"])
        self.assertEqual(r.headers["X-Frame-Options"], "DENY")


class TestRegistration(Base):
    def test_validation(self):
        self.login()
        r = self.post("/patients/new", {"full_name": "", "age": 5, "sex": "", "consent": ""})
        self.assertEqual(r.status_code, 200)
        for msg in ("name or initials", "between 18 and 120", "Choose male", "Consent must be confirmed"):
            self.assertIn(msg, r.text)

    def test_id_format_and_unique(self):
        a, b = self.register("A One"), self.register("B Two")
        self.assertRegex(a, r"^AD-[A-HJKMNP-Z2-9]{6}$")
        self.assertNotEqual(a, b)

    def test_sql_injection_text_is_inert(self):
        self.login()
        r = self.post("/patients/new", {"full_name": "Robert'); DROP TABLE patients;--", "age": 70, "sex": "male", "consent": "1"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.c.get("/?q=%27%20OR%201%3D1--").status_code, 200)
        self.assertEqual(self.c.get("/").status_code, 200)


def stage_form_from_row(stage_key, row, drop=()):
    m = ms.get_model(stage_key)
    form = {}
    for f in m.selected:
        if f in drop:
            continue
        form[f] = f"{float(row[f]):.6g}"
    return m, form


class TestModels(Base):
    def test_inference_matches_training_pipeline(self):
        """The web inference path must give exactly the pipeline's own probabilities."""
        cases = {
            "stage1": pd.read_csv(RAW_DIR / "dataset1.csv").iloc[:25],
            "stage2": pd.read_csv(RAW_DIR / "stage2_synthetic_cohortB.csv").iloc[:25],
            "stage3": pd.read_csv(RAW_DIR / "stage3_synthetic_cohortB.csv").iloc[:25],
        }
        for key, df in cases.items():
            m = ms.get_model(key)
            expected = m.pipe.predict_proba(df[m.candidates])[:, 1]
            got = []
            for _, row in df.iterrows():
                values = {f: float(row[f]) for f in m.selected}
                got.append(m.predict(values)["score"])
            np.testing.assert_allclose(got, expected, atol=1e-4, err_msg=key)

    def test_blank_fields_are_imputed_and_minimum_enforced(self):
        m = ms.get_model("stage1")
        row = pd.read_csv(RAW_DIR / "dataset1.csv").iloc[0]
        form = {f: str(row[f]) for f in m.selected}
        for f in m.selected[: m.n_total - m.min_filled]:
            form[f] = ""
        values, errors, _ = m.clean(form)
        self.assertFalse(errors)
        self.assertTrue(0 <= m.predict(values)["score"] <= 1)
        form[m.selected[-1]] = ""
        _, errors, _ = m.clean(form)
        self.assertIn("_form", errors)

    def test_hard_limits(self):
        m = ms.get_model("stage1")
        _, errors, _ = m.clean({"MMSE": "45"})
        self.assertIn("MMSE", errors)
        _, errors, _ = m.clean({"MMSE": "abc"})
        self.assertIn("enter a number", errors["MMSE"])
        _, errors, _ = m.clean({"MMSE": "nan"})
        self.assertIn("MMSE", errors)

    def test_feature_budget(self):
        for key in ("stage1", "stage2", "stage3"):
            n = ms.get_model(key).n_total
            self.assertTrue(10 <= n <= 18, f"{key} uses {n} features")


class TestWorkflow(Base):
    def run_stage(self, pid, n, key, df, drop_count=0):
        m = ms.get_model(key)
        row = df.iloc[3]
        _, form = stage_form_from_row(key, row)
        for f in [x for x in m.selected if x not in ("Age", "Sex")][:drop_count]:
            form[f] = ""
        page = self.c.get(f"/patients/{pid}/stage/{n}")
        self.assertEqual(page.status_code, 200)
        r = self.c.post(f"/patients/{pid}/stage/{n}", data={**form, "csrf_token": token(page.text)})
        self.assertEqual(r.status_code, 302, r.text[:400])
        return r.headers["Location"]

    def test_full_workflow(self):
        pid = self.register()
        home = self.c.get("/")
        self.assertIn(pid, home.text)
        self.run_stage(pid, 1, "stage1", pd.read_csv(RAW_DIR / "dataset1.csv"))
        loc2 = self.run_stage(pid, 2, "stage2", pd.read_csv(RAW_DIR / "stage2_synthetic_cohortB.csv"), drop_count=3)
        self.run_stage(pid, 3, "stage3", pd.read_csv(RAW_DIR / "stage3_synthetic_cohortB.csv"))
        res = self.c.get(loc2)
        self.assertEqual(res.status_code, 200)
        self.assertIn("not a diagnosis", res.text)
        self.assertIn("Fields left blank", res.text)
        detail = self.c.get(f"/patients/{pid}")
        self.assertIn("No MRI dataset", detail.text)
        self.assertIn("not merged into one risk number", detail.text)
        summary = json.loads(self.c.get(f"/api/patients/{pid}").text)
        done = [s["status"] for s in summary["stages"]]
        self.assertEqual(done, ["completed", "completed", "completed", "unavailable"])
        # all results hang off the same patient id
        con = sqlite3.connect(self.app.config["DATABASE"])
        self.assertEqual(con.execute("SELECT COUNT(*) FROM assessments WHERE patient_id=?", (pid,)).fetchone()[0], 3)
        # MRI page is honest
        self.assertIn("No model for this stage", self.c.get(f"/patients/{pid}/stage/4").text)

    def test_too_few_fields_rejected_and_nothing_saved(self):
        pid = self.register()
        page = self.c.get(f"/patients/{pid}/stage/1")
        r = self.c.post(f"/patients/{pid}/stage/1", data={"MMSE": "20", "csrf_token": token(page.text)})
        self.assertEqual(r.status_code, 200)
        self.assertIn("Fill at least", r.text)
        con = sqlite3.connect(self.app.config["DATABASE"])
        self.assertEqual(con.execute("SELECT COUNT(*) FROM assessments").fetchone()[0], 0)

    def test_unknown_patient_and_bad_ids(self):
        self.login()
        self.assertEqual(self.c.get("/patients/AD-ZZZZZZ").status_code, 404)
        self.assertEqual(self.c.get("/patients/../etc/passwd").status_code, 404)
        self.assertEqual(self.c.get("/assessments/9999").status_code, 404)
        self.assertEqual(self.c.get("/reports/stage1/../../secret.png").status_code, 404)


class TestAdminAndApi(Base):
    def test_admin_delete_and_export(self):
        pid = self.register("Del Me")
        TestWorkflow.run_stage(self, pid, 1, "stage1", pd.read_csv(RAW_DIR / "dataset1.csv"))
        admin = self.app.test_client()
        self.login("admin", client=admin)
        page = admin.get("/admin/")
        self.assertIn(pid, page.text)
        csv_out = admin.get("/admin/export.csv").text
        self.assertIn(pid, csv_out)
        self.assertNotIn("Del Me", csv_out)  # export carries no names
        bad = admin.post(f"/admin/patients/{pid}/delete", data={"confirm": "nope", "csrf_token": token(page.text)})
        self.assertEqual(bad.status_code, 302)
        self.assertIsNotNone(sqlite3.connect(self.app.config["DATABASE"]).execute(
            "SELECT 1 FROM patients WHERE patient_id=?", (pid,)).fetchone())
        admin.post(f"/admin/patients/{pid}/delete", data={"confirm": pid, "csrf_token": token(page.text)})
        con = sqlite3.connect(self.app.config["DATABASE"])
        self.assertIsNone(con.execute("SELECT 1 FROM patients WHERE patient_id=?", (pid,)).fetchone())
        self.assertEqual(con.execute("SELECT COUNT(*) FROM assessments").fetchone()[0], 0)

    def test_json_api(self):
        self.login()
        tok = self.c.get("/api/csrf").get_json()["token"]
        h = {"X-CSRF-Token": tok}
        r = self.c.post("/api/patients", json={"full_name": "Api Person", "age": 68, "sex": "male", "consent": True}, headers=h)
        self.assertEqual(r.status_code, 201)
        pid = r.get_json()["patient_id"]
        self.assertEqual(self.c.post("/api/patients", json={"full_name": "x"}, headers=h).status_code, 422)
        self.assertEqual(self.c.post("/api/patients", json={"full_name": "Api Person"}).status_code, 400)
        m = ms.get_model("stage3")
        row = pd.read_csv(RAW_DIR / "stage3_synthetic_cohortB.csv").iloc[0]
        r = self.c.post(f"/api/patients/{pid}/stages/3", json={f: float(row[f]) for f in m.selected}, headers=h)
        self.assertEqual(r.status_code, 201, r.text)
        self.assertIn(r.get_json()["band"], ("below", "borderline", "above"))
        self.assertEqual(self.c.post(f"/api/patients/{pid}/stages/4", json={}, headers=h).status_code, 409)
        self.assertEqual(self.c.get("/api/health").get_json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
