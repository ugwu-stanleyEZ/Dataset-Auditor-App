import io
import re
import sys
import pandas as pd
import streamlit as st
from difflib import SequenceMatcher

class DataAuditor:
    PLACEHOLDER_NULLS = {
        "", "na", "n/a", "null", "none", "nan", "-", "--", 
        "missing", "unknown", "?"
    }

    DATE_PATTERNS = [
        ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{2}-\d{2}$")),
        ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{2}/\d{2}$")),
        ("MM/DD/YYYY or DD/MM/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
        ("MM-DD-YYYY or DD-MM-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$")),
        ("DD Mon YYYY", re.compile(r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}$")),
        ("Mon DD, YYYY", re.compile(r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}$")),
        ("ISO with time", re.compile(r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}")),
    ]

    def __init__(self, df: pd.DataFrame, key_columns=None):
        self.df = df.copy()
        self.key_columns = key_columns
        self.report = {}

    @staticmethod
    def _is_text_col(series):
        return pd.api.types.is_string_dtype(series)


    # --- Content & Logical Checks ---

    def check_missing(self):
        findings = {}
        n = len(self.df)
        for col in self.df.columns:
            true_na = int(self.df[col].isna().sum())
            placeholder_count = 0
            if self._is_text_col(self.df[col]):
                normalized = self.df[col].dropna().astype(str).str.strip().str.lower()
                placeholder_count = int(normalized.isin(self.PLACEHOLDER_NULLS).sum())

            total_missing = true_na + placeholder_count
            if total_missing > 0:
                findings[col] = {
                    "missing_count": total_missing,
                    "missing_pct": round(total_missing / n * 100, 1) if n else 0,
                    "true_null": true_na,
                    "placeholder_null": placeholder_count,
                }
        self.report["missing"] = findings
        return findings

    def check_duplicates(self):
        findings = {}
        full_dupes = self.df.duplicated(keep=False)
        findings["full_row_duplicates"] = {
            "count": int(full_dupes.sum()),
            "row_indices": self.df[full_dupes].index.tolist()[:20],
        }
        if self.key_columns:
            key_dupes = self.df.duplicated(subset=self.key_columns, keep=False)
            findings["key_column_duplicates"] = {
                "key_columns": self.key_columns,
                "count": int(key_dupes.sum()),
                "row_indices": self.df[key_dupes].index.tolist()[:20],
            }
        self.report["duplicates"] = findings
        return findings

    def check_typos(self, similarity_threshold=0.85):
        findings = {}
        for col in self.df.columns:
            if not self._is_text_col(self.df[col]):
                continue
            s = self.df[col].dropna().astype(str).str.strip()
            unique_vals = sorted(set(s.unique()))
            n = len(unique_vals)
            if n < 2 or n > 150: # Skip low or high cardinality
                continue

            pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = unique_vals[i], unique_vals[j]
                    if a.lower() == b.lower():
                        continue # Skip casing variants (handled in casing check)
                    ratio = SequenceMatcher(None, a.lower(), b.lower()).ratio()
                    if ratio >= similarity_threshold:
                        pairs.append((a, b, round(ratio, 2)))
            if pairs:
                findings[col] = pairs
        self.report["possible_typos"] = findings
        return findings


    # --- Formatting & Structural Checks ---

    def check_date_formats(self):
        findings = {}
        for col in self.df.columns:
            if not self._is_text_col(self.df[col]):
                continue
            name_hint = "date" in col.lower() or "time" in col.lower()
            s = self.df[col].dropna().astype(str).str.strip()
            if s.empty:
                continue

            bucket_examples = {}
            matched_count = 0
            for v in s:
                for label, pattern in self.DATE_PATTERNS:
                    if pattern.match(v):
                        bucket_examples.setdefault(label, set()).add(v)
                        matched_count += 1
                        break

            share_matched = matched_count / len(s) if len(s) else 0
            if share_matched >= 0.5 and (name_hint or share_matched >= 0.8):
                if len(bucket_examples) > 1:
                    findings[col] = {label: list(vals)[:5] for label, vals in bucket_examples.items()}
        self.report["mixed_date_formats"] = findings
        return findings

    def check_text_casing(self):
        findings = {}
        for col in self.df.columns:
            if not self._is_text_col(self.df[col]):
                continue
            s = self.df[col].dropna().astype(str)
            if s.empty:
                continue
            unique_vals = s.unique()
            if len(unique_vals) > 200:
                continue

            normalized_map = {}
            for v in unique_vals:
                norm = v.strip().lower()
                normalized_map.setdefault(norm, set()).add(v)

            inconsistent = {norm: list(variants) for norm, variants in normalized_map.items() if len(variants) > 1}
            if inconsistent:
                findings[col] = inconsistent
        self.report["text_casing"] = findings
        return findings

    def check_units(self):
        findings = {}
        pattern = re.compile(r"^-?\d+(\.\d+)?\s*([A-Za-z%]+)$")
        for col in self.df.columns:
            if not self._is_text_col(self.df[col]):
                continue
            s = self.df[col].dropna().astype(str).str.strip()
            units_found = set()
            for v in s:
                m = pattern.match(v)
                if m:
                    units_found.add(m.group(2).lower())
            if len(units_found) > 1:
                findings[col] = sorted(list(units_found))
        self.report["mixed_units"] = findings
        return findings

    def check_data_types(self):
        findings = {}
        for col in self.df.columns:
            if not self._is_text_col(self.df[col]):
                continue
            s = self.df[col].dropna().astype(str).str.strip()
            if s.empty:
                continue

            def is_numeric(x):
                try:
                    float(x.replace(",", ""))
                    return True
                except ValueError:
                    return False

            numeric_mask = s.apply(is_numeric)
            frac_numeric = float(numeric_mask.mean())
            if 0.6 <= frac_numeric < 1.0:
                bad_values = s[~numeric_mask].unique().tolist()[:10]
                findings[col] = {
                    "fraction_numeric": round(frac_numeric, 2),
                    "non_numeric_examples": bad_values,
                }
        self.report["type_mismatches"] = findings
        return findings


    # --- Orchestration & Output ---

    def run_full_audit(self):
        self.check_missing()
        self.check_duplicates()
        self.check_typos()
        self.check_date_formats()
        self.check_text_casing()
        self.check_units()
        self.check_data_types()
        return self.report

    def _print_section(self, key, title, formatter=None):
        findings = self.report.get(key, {})
        if key == "duplicates":
            full = findings.get("full_row_duplicates", {}).get("count", 0)
            key_dupes = findings.get("key_column_duplicates", {}).get("count", None)
            if full or key_dupes:
                print(f" ⚠ {title}")
                print(f"   full-row duplicates: {full}")
                if key_dupes is not None:
                    cols = findings["key_column_duplicates"]["key_columns"]
                    print(f"   duplicates by key columns {cols}: {key_dupes}")
            else:
                print(f" ✓ {title}: none found")
            return

        if not findings:
            print(f" ✓ {title}: none found")
            return

        print(f" ⚠ {title} — {len(findings)} column(s) affected")
        for col, detail in findings.items():
            print(f"   • {col}: {formatter(detail) if formatter else detail}")

    def print_report(self):
        if not self.report:
            self.run_full_audit()
        n_rows, n_cols = self.df.shape
        print("=" * 72)
        print(f"DATA AUDIT REPORT — {n_rows} rows x {n_cols} columns")
        print("=" * 72)
        print("\nFORMATTING & STRUCTURAL INCONSISTENCIES")
        print("-" * 72)
        self._print_section("mixed_date_formats", "Mixed date/time formats")
        self._print_section("text_casing", "Inconsistent text casing / spacing")
        self._print_section("mixed_units", "Inconsistent units of measurement")
        self._print_section("type_mismatches", "Mismatched data types")
        print("\nCONTENT & LOGICAL INCONSISTENCIES")
        print("-" * 72)
        self._print_section("missing", "Missing / null values",
                            formatter=lambda d: f"{d['missing_count']} missing ({d['missing_pct']}%)")
        self._print_section("duplicates", "Duplicate records")
        self._print_section("possible_typos", "Typos / spelling variations")
        print("\n" + "=" * 72)


#_______STREAMLIT WEB INTERFACE _________


#caching the dataset loader so its fast and responsive
@st.cache_data
def load_upload_file(uploaded_file):
    #check file extension and parse accordingly
    if uploaded_file.name.endswith("csv"):
        return pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file, engine="openpyxl")
    elif uploaded_file.name.endswith(".xls"):
        try:
            #attempt to read as a legacy excel file
            return pd.read_excel(uploaded_file)
        except Exception:
            #fallback if the file is actually a csv saved with .xlsnextension
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file)
    return None
    
@st.cache_data
def load_google_sheet(gsheet_url):
    #converting standard shared link ti a direct CSV export link
    if "/edit" in gsheet_url:
        export_url = gsheet_url.split("/edit")[0] + "/export)?format=csv"
    elif gsheet_url.endswith("/export?format=csv"):
        export_url = gsheet_url
    else:
        export_url = gsheet_url.rstrip("/") + "/export?format=csv"
    return pd.read_csv(export_url)    

#web app titles and write up
st.set_page_config(page_title = "DataSet Auditor App", page_icon =":search:" , layout = "centered")

st.title("Dataset Auditor")
st.write("Upload any dataset below to automatically run a diagnostic check for common unclean data errors.")

#type of file uploads (CSV, Excel, Google sheet)
uploaded_file = st.file_uploader("Upload your Dataset (CSV or Excel Sheet)", type = ["csv", "xlsx", "xls"])
gsheet_url = st.text_input(
    "Or paste a public Google Sheet link:",
    placeholder = "https://docs.google.com/spreadsheets/d/.../edit"
)

#if dataset is not present
df = None
file_label = "dataset"

if uploaded_file is not None:
    file_label = uploaded_file.name
    try:
        df  = load_upload_file(uploaded_file)
        st.success(
            f"Successfully Loaded **{uploaded_file.name}** ({df.shape[0]} rows, {df.shape[1]} columns)" 
        )
    except Exception as e:
        st.error(f"Error reading File: {e}")
elif gsheet_url.strip() !="":
    file_label = "google_sheet"
    try:
        df = load_google_sheet(gsheet_url)
        st.success(
            f"Successfully Loaded Google Sheet ({df.shape[0]} rows, {df.shape[1]} columns)"
            )     
    except Exception as e:
        st.error (f"Error reading Google Sheet link: {e}")


#Web app Display view
#Running Audit if dataset is present
if df is not None:
    with st.expander("Preview Raw Data (First 5 Rows)"):
        st.dataframe(df.head())

    if st.button("Run Full Audit Report", type = "primary"):
        with st.spinner("Auditing dataset for errors......."):
            buffer = io.StringIO()
            sys.stdout = buffer

            auditor = DataAuditor(df)
            auditor.run_full_audit()
            auditor.print_report()

            sys.stdout = sys.__stdout__
            report_text = buffer.getvalue()

            st.subheader("Audit Results Summary")
            st.code(report_text, language = "text")

            #User download section
            st.download_button(
                label = "Download Audit Report (.txt)", 
                data= report_text,
                file_name = f"audit_report_{file_label}.txt",
                mime = "text/plain"
            )
 
