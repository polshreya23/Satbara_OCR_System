import json
import os
import re
from collections.abc import Mapping
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_system"
REF_CSV = DEMO_DIR / "demo_reference.csv"
OUT_DIR = DEMO_DIR / "searched_outputs"

SIX_FIELDS = [
    "owner_name",
    "village",
    "taluka",
    "district",
    "survey_number",
    "area",
]
REQUIRED_COLUMNS = {"document_id", "pdf_filename", *SIX_FIELDS}
OUTPUT_COLUMNS = [
    "document_id",
    "pdf_filename",
    *SIX_FIELDS,
    "verification_status",
]
DEMO_CREDENTIALS = {
    "user": ("user@example.com", "user123"),
    "admin": ("admin@example.com", "admin123"),
}
FILTER_DEFAULTS = {
    "admin_district": "Select district",
    "admin_taluka": "All",
    "admin_village": "All",
}


def load_reference(secrets=None, environment=None) -> pd.DataFrame:
    secrets = _load_secrets() if secrets is None else secrets
    environment = os.environ if environment is None else environment
    data_secrets = _secret_section(secrets, "data")
    reference_csv = data_secrets.get("reference_csv")
    if reference_csv:
        if not isinstance(reference_csv, str):
            raise ValueError("The data.reference_csv secret must contain CSV text.")
        frame = pd.read_csv(
            StringIO(reference_csv), encoding="utf-8-sig", dtype=str
        ).fillna("")
    else:
        reference_path = _reference_path(secrets, environment)
        if not reference_path.is_file():
            raise FileNotFoundError(
                "Reference data is unavailable. Configure data.reference_csv in "
                "Streamlit secrets or provide a local reference CSV."
            )
        frame = pd.read_csv(reference_path, encoding="utf-8-sig", dtype=str).fillna("")

    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Reference CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    return frame


def _load_secrets():
    try:
        return dict(st.secrets)
    except StreamlitSecretNotFoundError:
        return {}


def _secret_section(secrets, name: str) -> Mapping:
    section = secrets.get(name, {})
    return section if isinstance(section, Mapping) else {}


def _reference_path(secrets, environment) -> Path:
    data_secrets = _secret_section(secrets, "data")
    configured_path = (
        environment.get("SATBARA_REFERENCE_CSV")
        or secrets.get("SATBARA_REFERENCE_CSV")
        or data_secrets.get("reference_csv_path")
    )
    path = Path(configured_path).expanduser() if configured_path else REF_CSV
    return path if path.is_absolute() else ROOT / path


def credentials_for(role: str, secrets=None, environment=None) -> tuple[str, str]:
    if role not in DEMO_CREDENTIALS:
        raise ValueError(f"Unsupported login role: {role}")

    secrets = _load_secrets() if secrets is None else secrets
    environment = os.environ if environment is None else environment
    auth_secrets = _secret_section(secrets, "auth")
    prefix = role.upper()
    default_email, default_password = DEMO_CREDENTIALS[role]
    email = environment.get(f"{prefix}_LOGIN_EMAIL")
    if email is None:
        email = secrets.get(f"{prefix}_LOGIN_EMAIL")
    if email is None:
        email = auth_secrets.get(f"{role}_email")
    if email is None:
        email = default_email

    password = environment.get(f"{prefix}_LOGIN_PASSWORD")
    if password is None:
        password = secrets.get(f"{prefix}_LOGIN_PASSWORD")
    if password is None:
        password = auth_secrets.get(f"{role}_password")
    if password is None:
        password = default_password
    return str(email).strip(), str(password)


def _private_reference_data_configured(secrets, environment) -> bool:
    reference_csv = _secret_section(secrets, "data").get("reference_csv")
    if reference_csv:
        return True
    return _reference_path(secrets, environment).resolve() != REF_CSV.resolve()


def _custom_credentials_configured(secrets, environment) -> bool:
    for role, defaults in DEMO_CREDENTIALS.items():
        email, password = credentials_for(role, secrets, environment)
        if (
            not email
            or not password
            or email.casefold() == defaults[0].casefold()
            or password == defaults[1]
        ):
            return False
    return True


def load_saved_outputs() -> tuple[pd.DataFrame, list[str]]:
    empty_frame = pd.DataFrame(columns=OUTPUT_COLUMNS)
    if not OUT_DIR.exists():
        return empty_frame, []

    try:
        output_files = sorted(OUT_DIR.glob("*.json"), key=lambda path: path.name.casefold())
    except OSError as error:
        return empty_frame, [f"Could not list saved JSON outputs: {error}"]

    records_by_id: dict[str, tuple[int, dict[str, str]]] = {}
    errors = []
    for output_file in output_files:
        try:
            data = json.loads(output_file.read_text(encoding="utf-8-sig"))
            modified_at = output_file.stat().st_mtime_ns
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            errors.append(f"{output_file.name}: {error}")
            continue

        if not isinstance(data, dict):
            errors.append(f"{output_file.name}: expected a JSON object.")
            continue

        nested_fields = data.get("fields")
        fields = nested_fields if isinstance(nested_fields, dict) else data
        if not any(field in fields for field in SIX_FIELDS):
            errors.append(f"{output_file.name}: no Satbara fields were found.")
            continue

        pdf_filename = str(data.get("pdf_filename") or "").strip()
        document_id = str(
            data.get("document_id")
            or (Path(pdf_filename).stem if pdf_filename else output_file.stem)
        ).strip()
        if not document_id:
            errors.append(f"{output_file.name}: document ID is missing.")
            continue

        record = {
            "document_id": document_id,
            "pdf_filename": pdf_filename or f"{document_id}.pdf",
            **{
                field: "" if fields.get(field) is None else str(fields.get(field)).strip()
                for field in SIX_FIELDS
            },
            "verification_status": str(data.get("verification_status") or "").strip(),
        }
        record_key = document_id.casefold()
        existing = records_by_id.get(record_key)
        if existing is None or modified_at >= existing[0]:
            records_by_id[record_key] = (modified_at, record)

    records = sorted(
        (entry[1] for entry in records_by_id.values()),
        key=lambda record: record["document_id"].casefold(),
    )
    return pd.DataFrame(records, columns=OUTPUT_COLUMNS), errors


def find_document(frame: pd.DataFrame, filename: str) -> pd.Series | None:
    basename = Path(filename).name
    stem = Path(basename).stem
    query = basename.casefold()
    query_stem = stem.casefold()

    by_filename = frame["pdf_filename"].str.strip().str.casefold() == query
    by_stem = frame["document_id"].str.strip().str.casefold() == query_stem
    matches = frame[by_filename | by_stem]
    if matches.empty:
        return None
    if len(matches) > 1:
        raise ValueError(f"More than one reference record matches {basename}.")
    return matches.iloc[0]


def build_user_output(row: pd.Series) -> dict:
    document_id = row["document_id"].strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", document_id) or document_id in {".", ".."}:
        raise ValueError("The matched document has an invalid document ID.")

    return {
        "output_type": "VERIFIED REFERENCE OUTPUT",
        "document_id": document_id,
        "pdf_filename": row["pdf_filename"].strip(),
        "verification_status": row.get("verification_status", "").strip(),
        "fields": {field: row[field].strip() for field in SIX_FIELDS},
    }


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --indigo: #3B28CC;
            --deep-indigo: #1E1348;
            --ink: #241d42;
            --muted: #716d83;
            --line: #e8e7ef;
            --soft: #f5f5f9;
        }
        .stApp { background: #f7f7fb; color: var(--ink); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] {
            background: var(--deep-indigo);
            border-right: 0;
        }
        [data-testid="stSidebar"] * { color: #f7f5ff; }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
            background: transparent;
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 10px;
            color: #f7f5ff;
            text-align: left;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
            background: rgba(255,255,255,.12);
            border-color: rgba(255,255,255,.36);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 650;
            min-height: 2.7rem;
        }
        .stButton > button[kind="primary"],
        .stDownloadButton > button {
            background: var(--indigo);
            border-color: var(--indigo);
            color: white;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button:hover {
            background: var(--deep-indigo);
            border-color: var(--deep-indigo);
            color: white;
        }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 4px 16px rgba(30,19,72,.04);
        }
        [data-testid="stMetric"],
        [data-testid="stMetric"] p,
        [data-testid="stMetric"] div,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            opacity: 1 !important;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #0F172A !important;
            font-weight: 650;
            opacity: 1 !important;
        }
        [data-testid="stTextInputRootElement"] input,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input {
            background-color: #FFFFFF;
            color: #0F172A !important;
            opacity: 1 !important;
        }
        [data-testid="stAlert"],
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div {
            color: #0F172A !important;
            opacity: 1 !important;
        }
        [data-testid="stFileUploader"] {
            background: white;
            border: 1px dashed #bdb8df;
            border-radius: 14px;
            padding: 12px;
        }
        .stButton > button[kind="secondary"] {
            background: #FFFFFF;
            border: 1px solid #475569;
            color: #0F172A;
        }
        .stButton > button[kind="secondary"]:hover {
            background: #EEF2FF;
            border-color: var(--indigo);
            color: #0F172A;
        }
        .top-brand { color: var(--deep-indigo); font-size: 1.15rem; font-weight: 800; }
        .public-nav { align-items: center; display: flex; gap: 30px; justify-content: flex-end; }
        .public-nav a {
            color: var(--deep-indigo);
            font-size: .95rem;
            font-weight: 650;
            text-decoration: none;
        }
        .public-nav a:hover { color: var(--indigo); }
        .eyebrow {
            color: var(--indigo);
            font-size: .82rem;
            font-weight: 750;
            letter-spacing: .08em;
            text-transform: uppercase;
        }
        .hero-title {
            color: var(--deep-indigo);
            font-size: clamp(2.1rem, 4vw, 3.4rem);
            font-weight: 850;
            letter-spacing: -.04em;
            line-height: 1.1;
            margin: .5rem 0 1rem;
        }
        .hero-copy { color: var(--muted); font-size: 1.08rem; line-height: 1.7; }
        .feature-card, .paper-card {
            background: white;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 16px;
            min-height: 78px;
        }
        .feature-card strong { color: var(--deep-indigo); }
        .feature-card span { color: var(--muted); font-size: .9rem; }
        .paper-card {
            background: #fffefa;
            border: 1px solid #dcd7c7;
            box-shadow: 0 18px 48px rgba(30,19,72,.14);
            color: #34302b;
            font-family: Georgia, "Noto Serif Devanagari", serif;
            margin: 12px auto;
            max-width: 430px;
            padding: 26px;
            transform: rotate(1deg);
        }
        .paper-heading { border-bottom: 2px solid #8a7959; padding-bottom: 12px; text-align: center; }
        .paper-stamp {
            border: 2px solid #b45b4b;
            border-radius: 50%;
            color: #b45b4b;
            display: inline-block;
            font-size: .75rem;
            margin-top: 12px;
            padding: 9px;
            transform: rotate(-12deg);
        }
        .paper-row { border-bottom: 1px solid #e8e1d3; display: flex; justify-content: space-between; padding: 9px 0; }
        .role-badge {
            background: #eeeaff;
            border: 1px solid #dcd5ff;
            border-radius: 999px;
            color: var(--deep-indigo);
            display: inline-block;
            font-size: .88rem;
            font-weight: 700;
            padding: 8px 14px;
        }
        .section-title { color: var(--deep-indigo); font-weight: 800; }
        .small-muted { color: var(--muted); font-size: .9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_screen(screen: str) -> None:
    st.session_state["screen"] = screen


def render_public_nav() -> None:
    brand, links = st.columns([4, 3])
    with brand:
        st.markdown(
            '<div id="home" class="top-brand">Satbara OCR System</div>',
            unsafe_allow_html=True,
        )
    with links:
        st.markdown(
            '<nav class="public-nav"><a href="#home">Home</a>'
            '<a href="#about">About</a><a href="#contact">Contact</a></nav>',
            unsafe_allow_html=True,
        )
    st.divider()


def render_document_art() -> None:
    st.markdown(
        """
        <div class="paper-card">
          <div class="paper-heading">
            <div>महाराष्ट्र शासन</div>
            <strong>गाव नमुना ७ / १२</strong>
            <div>अधिकार अभिलेख व पीक पाहणी</div>
          </div>
          <div class="paper-row"><span>खातेदार</span><strong>श्री. नमुना देशमुख</strong></div>
          <div class="paper-row"><span>गाव</span><strong>नमुना गाव</strong></div>
          <div class="paper-row"><span>तालुका</span><strong>नमुना तालुका</strong></div>
          <div class="paper-row"><span>सर्वे नंबर</span><strong>१२३/४</strong></div>
          <div class="paper-row"><span>क्षेत्र</span><strong>१.२५.००</strong></div>
          <div style="text-align:center"><span class="paper-stamp">काल्पनिक नमुना</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing() -> None:
    render_public_nav()
    left, right = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
    with left:
        st.markdown('<div class="eyebrow">Land records, made accessible</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-title">Marathi Satbara (7/12)<br>Land Record OCR System</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="hero-copy">Upload a Satbara document and view its structured land-record details in one clear, downloadable result.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        feature_left, feature_right = st.columns(2)
        with feature_left:
            st.markdown(
                '<div class="feature-card">🔎 <strong>OCR Extraction (Marathi)</strong><br><span>Marathi document workflow</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="feature-card">📄 <strong>JSON Export</strong><br><span>Download structured output</span></div>',
                unsafe_allow_html=True,
            )
        with feature_right:
            st.markdown(
                '<div class="feature-card">📋 <strong>Field-wise Information</strong><br><span>Key record details at a glance</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="feature-card">🔐 <strong>Secure &amp; Role-based Access</strong><br><span>Separate user and admin views</span></div>',
                unsafe_allow_html=True,
            )
        st.write("")
        user_button, admin_button = st.columns(2)
        if user_button.button(
            "User Login", type="primary", key="landing_user_login_button",
            width="stretch",
        ):
            set_screen("login_user")
            st.rerun()
        if admin_button.button(
            "Admin Login", key="landing_admin_login_button", width="stretch"
        ):
            set_screen("login_admin")
            st.rerun()
    with right:
        render_document_art()

    st.divider()
    about_col, contact_col = st.columns(2)
    with about_col:
        st.markdown('<div id="about" class="section-title">About the system</div>', unsafe_allow_html=True)
        st.write(
            "The demo presents Satbara reference information as structured fields, "
            "with role-based access and downloadable JSON."
        )
    with contact_col:
        st.markdown('<div id="contact" class="section-title">Contact</div>', unsafe_allow_html=True)
        st.write("For this local demonstration, contact your project administrator.")
    st.caption(
        "Local demo credentials are documented in README.md. "
        "Set Streamlit secrets before configuring private reference data."
    )


def render_login(role: str) -> None:
    st.markdown('<div class="top-brand">Satbara OCR System</div>', unsafe_allow_html=True)
    st.divider()
    title = "User Login" if role == "user" else "Admin Login"
    st.markdown(f'<div class="eyebrow">{title}</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title" style="font-size:2.4rem">Welcome back</div>', unsafe_allow_html=True)
    st.markdown('<div class="small-muted">Sign in with the credentials for your selected role.</div>', unsafe_allow_html=True)
    _, form_col, _ = st.columns([1, 2, 1])
    with form_col:
        with st.container(border=True):
            email, password = credentials_for(role)
            st.subheader(title)
            with st.form(key=f"{role}_login"):
                entered_email = st.text_input("Email ID")
                entered_password = st.text_input("Password", type="password")
                submitted = st.form_submit_button(
                    "Log in", type="primary", width="stretch"
                )
            if submitted:
                secrets = _load_secrets()
                if (
                    _private_reference_data_configured(secrets, os.environ)
                    and not _custom_credentials_configured(secrets, os.environ)
                ):
                    st.error(
                        "Private reference data requires custom User and Admin "
                        "credentials in Streamlit secrets or environment variables."
                    )
                elif (
                    entered_email.strip().casefold() == email.casefold()
                    and entered_password == password
                ):
                    st.session_state["role"] = role
                    st.session_state["email"] = email
                    set_screen(f"dashboard_{role}")
                    st.rerun()
                else:
                    st.error(f"Incorrect {role} email ID or password.")
            if st.button("← Back to Home", key=f"back_{role}"):
                set_screen("home")
                st.rerun()


def logout(role: str) -> None:
    for key in (
        "role",
        "email",
        "searched_documents",
        "user_section",
        "admin_section",
        "admin_applied_filter",
        *FILTER_DEFAULTS,
    ):
        st.session_state.pop(key, None)
    st.session_state["screen"] = f"login_{role}"


def render_dashboard_header(role: str) -> None:
    title = "User Dashboard" if role == "user" else "Admin Dashboard"
    heading, badge, logout_col = st.columns(
        [5, 1.5, 1.1], vertical_alignment="center"
    )
    heading.markdown(f"## {title}")
    badge.markdown(
        f'<div style="text-align:right"><span class="role-badge">'
        f'{st.session_state.get("email", DEMO_CREDENTIALS[role][0])}</span></div>',
        unsafe_allow_html=True,
    )
    if logout_col.button(
        "Logout", key=f"{role}_top_logout", type="primary", width="stretch"
    ):
        logout(role)
        st.rerun()


def render_sidebar(role: str) -> str:
    sidebar = st.sidebar
    sidebar.markdown(
        '<div style="font-size:1.2rem;font-weight:850;padding:8px 0 20px">'
        'Satbara OCR System</div>',
        unsafe_allow_html=True,
    )
    if role == "user":
        items = ["Upload Document", "My Documents", "Profile"]
        default = "Upload Document"
    else:
        items = [
            "Dashboard",
            "Extract Satbara",
            "Filter & Search",
            "All Records",
            "Users",
            "Reports",
        ]
        default = "Dashboard"

    current = st.session_state.get(f"{role}_section", default)
    for index, item in enumerate(items):
        if sidebar.button(item, key=f"{role}_nav_{index}", width="stretch"):
            current = item
            st.session_state[f"{role}_section"] = item
    sidebar.divider()
    sidebar.caption(st.session_state.get("email", DEMO_CREDENTIALS[role][0]))
    if sidebar.button("Logout", key=f"{role}_logout", width="stretch"):
        logout(role)
        st.rerun()
    return current


def render_pdf_preview(uploaded_file) -> None:
    st.markdown('<div class="section-title">Uploaded PDF Preview</div>', unsafe_allow_html=True)
    try:
        import fitz
        from PIL import Image
    except ImportError:
        st.info("PDF image preview is unavailable because PyMuPDF or Pillow is not installed.")
        return

    try:
        with fitz.open(stream=uploaded_file.getvalue(), filetype="pdf") as document:
            if document.page_count == 0:
                st.info("This PDF has no pages to preview.")
                return
            page = document.load_page(0)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            st.image(image, caption=uploaded_file.name, width="stretch")
    except Exception as error:
        st.warning(f"Could not render this PDF preview: {error}")


def render_document_lookup(frame: pd.DataFrame, title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="small-muted">Select a PDF to match its filename or document ID against the reference CSV.</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Upload Satbara (7/12) Document",
        type=["pdf"],
        key=f"pdf_upload_{st.session_state.get('role', 'guest')}",
        help="Choose a PDF whose filename matches a record in demo_reference.csv.",
    )
    if uploaded_file is None:
        return

    try:
        row = find_document(frame, uploaded_file.name)
        if row is None:
            st.error(f"No reference record found for {Path(uploaded_file.name).name}.")
            return

        output = build_user_output(row)
        json_text = json.dumps(output, ensure_ascii=False, indent=2)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUT_DIR / f"{output['document_id']}.json"
        output_path.write_text(json_text, encoding="utf-8")
    except (OSError, ValueError) as error:
        st.error(f"Could not create the search output: {error}")
        return

    success, download = st.columns([4, 1.4], vertical_alignment="center")
    success.success("Extraction Completed Successfully!")
    download.download_button(
        "Download JSON",
        data=json_text.encode("utf-8"),
        file_name=f"{output['document_id']}.json",
        mime="application/json",
        key=f"download_{output['document_id']}",
        width="stretch",
    )
    st.caption(f"Matched {output['pdf_filename']} · JSON saved to {output_path}")

    history = st.session_state.setdefault("searched_documents", [])
    if not any(item["document_id"] == output["document_id"] for item in history):
        history.append(
            {"document_id": output["document_id"], "pdf_filename": output["pdf_filename"]}
        )

    details_col, preview_col = st.columns([1, 1], gap="large")
    with details_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">Extracted Details (JSON Preview)</div>', unsafe_allow_html=True)
            for field in SIX_FIELDS:
                st.markdown(
                    f'<div class="paper-row"><span>{field.replace("_", " ").title()}</span>'
                    f'<strong>{output["fields"][field] or "—"}</strong></div>',
                    unsafe_allow_html=True,
                )
            with st.expander("View JSON"):
                st.json(output)
    with preview_col:
        with st.container(border=True):
            render_pdf_preview(uploaded_file)


def render_user_dashboard(frame: pd.DataFrame | None, section: str) -> None:
    render_dashboard_header("user")
    render_user_overview()
    if section == "My Documents":
        st.subheader("My Documents")
        documents = st.session_state.get("searched_documents", [])
        if documents:
            st.dataframe(pd.DataFrame(documents), width="stretch", hide_index=True)
        else:
            st.info("Your searched documents will appear here after you upload a PDF.")
    elif section == "Profile":
        st.subheader("Profile")
        st.markdown(
            f'<div class="role-badge">{st.session_state.get("email", DEMO_CREDENTIALS["user"][0])}</div>',
            unsafe_allow_html=True,
        )
        st.write("Role: User")
    elif frame is None:
        st.info(
            "Reference data is unavailable. Configure data.reference_csv in "
            "Streamlit secrets or provide a local reference CSV to enable lookup."
        )
    else:
        render_document_lookup(frame, "Upload Satbara (7/12) Document")


def render_user_overview() -> None:
    with st.container(border=True):
        st.subheader("Your session")
        account, role = st.columns(2)
        account.markdown(f"**Signed in as:** {st.session_state.get('email', '')}")
        role.markdown("**Role:** User")
        st.caption(
            "Choose a PDF whose filename matches a reference record. The app "
            "looks up that record; it does not run OCR on the uploaded file."
        )

    with st.expander("Satbara field guide and verification tips"):
        field_col, verification_col = st.columns(2)
        with field_col:
            st.markdown(
                "**Key 7/12 fields**\n"
                "- **गाव / Village:** village named in the land record.\n"
                "- **तालुका / Taluka:** administrative sub-district.\n"
                "- **जिल्हा / District:** district where the land is recorded.\n"
                "- **सर्व्हे / गट नंबर:** survey or group identifier for the parcel.\n"
                "- **क्षेत्र / Area:** recorded parcel area and its units.\n"
                "- **खातेदार / Account holder:** person or account listed in the record.\n"
                "- **पीक / अधिकार नोंदी:** crop details and recorded rights/changes."
            )
        with verification_col:
            st.markdown(
                "**Before relying on a result**\n"
                "- Compare names, survey numbers, digits, decimals, and units with the source.\n"
                "- Review any `[UNVERIFIED]` text manually; OCR output is not an official record.\n"
                "- Confirm that the PDF is the intended document before sharing an export."
            )

    with st.expander("OCR evaluation summary"):
        metrics = st.columns(5)
        metrics[0].metric("CER · validation n=30", "32.72%")
        metrics[1].metric("WER · validation n=30", "77.78%")
        metrics[2].metric("Exact Match", "Not reported")
        metrics[3].metric("Field Extraction", "Not reported")
        metrics[4].metric("Classification", "Not reported")
        st.caption(
            "The documented validation set contains 30 samples. Results for "
            "50-, 100-, or 150-document sets and 70–75% accuracy figures are "
            "not available in the project reports. CER/WER are error rates; "
            "lower is better."
        )


def _admin_district_changed() -> None:
    st.session_state["admin_taluka"] = "All"
    st.session_state["admin_village"] = "All"


def _admin_taluka_changed() -> None:
    st.session_state["admin_village"] = "All"


def _reset_admin_filters() -> None:
    st.session_state.update(FILTER_DEFAULTS)
    st.session_state["admin_applied_filter"] = None


def _unique_values(frame: pd.DataFrame, column: str) -> list[str]:
    return sorted(value for value in frame[column].str.strip().unique() if value)


def render_admin_metrics(frame: pd.DataFrame) -> None:
    status = frame.get("verification_status", pd.Series("", index=frame.index)).str.upper()
    verified = int(
        (
            status.str.contains("VERIFIED", na=False)
            & ~status.str.contains("UNVERIFIED|PENDING", na=False)
        ).sum()
    )
    pending = int(status.str.contains("UNVERIFIED|PENDING", na=False).sum())
    processed = int(
        frame[["document_id", "pdf_filename"]].apply(
            lambda row: bool(row["document_id"].strip() and row["pdf_filename"].strip()),
            axis=1,
        ).sum()
    )
    metrics = st.columns(5)
    metrics[0].metric("Total Documents", f"{len(frame):,}")
    metrics[1].metric("Processed", f"{processed:,}")
    metrics[2].metric("Verified", f"{verified:,}")
    metrics[3].metric("Pending / Unverified", f"{pending:,}")
    metrics[4].metric("Records in Database", f"{len(frame):,}")


def _filter_records(
    frame: pd.DataFrame, selected: tuple[str, str, str]
) -> pd.DataFrame:
    district, taluka, village = selected
    filtered = frame
    if district not in ("Select district", "All"):
        filtered = filtered[filtered["district"].str.strip() == district]
    if taluka != "All":
        filtered = filtered[filtered["taluka"].str.strip() == taluka]
    if village != "All":
        filtered = filtered[filtered["village"].str.strip() == village]
    return filtered


def render_location_filter(frame: pd.DataFrame) -> None:
    for key, default in FILTER_DEFAULTS.items():
        st.session_state.setdefault(key, default)
    st.session_state.setdefault("admin_applied_filter", None)

    filter_panel, records_panel = st.columns([1, 2.1], gap="large")
    with filter_panel:
        with st.container(border=True):
            st.markdown('<div class="section-title">Filter by Location</div>', unsafe_allow_html=True)
            districts = ["Select district", "All"] + _unique_values(frame, "district")
            district = st.selectbox(
                "District",
                districts,
                key="admin_district",
                on_change=_admin_district_changed,
            )

            if district == "Select district":
                district_frame = frame.iloc[0:0]
            elif district == "All":
                district_frame = frame
            else:
                district_frame = frame[frame["district"].str.strip() == district]
            talukas = ["All"] + _unique_values(district_frame, "taluka")
            taluka = st.selectbox(
                "Taluka",
                talukas,
                key="admin_taluka",
                on_change=_admin_taluka_changed,
            )

            if taluka == "All":
                taluka_frame = district_frame
            else:
                taluka_frame = district_frame[district_frame["taluka"].str.strip() == taluka]
            villages = ["All"] + _unique_values(taluka_frame, "village")
            village = st.selectbox("Village", villages, key="admin_village")

            apply_col, reset_col = st.columns(2)
            apply_clicked = apply_col.button(
                "Apply Filter",
                type="primary",
                key="admin_apply_filter",
                width="stretch",
            )
            reset_col.button(
                "Reset", key="admin_reset_filter", on_click=_reset_admin_filters,
                width="stretch",
            )

    current_filter = (district, taluka, village)
    has_location_filter = any(
        value not in ("Select district", "All") for value in current_filter
    )
    if apply_clicked:
        st.session_state["admin_applied_filter"] = (
            current_filter if has_location_filter else None
        )

    applied_filter = st.session_state.get("admin_applied_filter")
    with records_panel:
        st.markdown('<div class="section-title">Filtered Satbara Records</div>', unsafe_allow_html=True)
        if not applied_filter:
            st.info(
                "Select a District, Taluka, or Village and click Apply Filter "
                "to view matching Satbara records."
            )
        elif applied_filter != current_filter:
            st.info("Your filter selections changed. Click Apply Filter to refresh the results.")
        else:
            results = _filter_records(frame, applied_filter)
            if results.empty:
                st.warning("No records match the selected location.")
            else:
                columns = [
                    "document_id",
                    "pdf_filename",
                    *SIX_FIELDS,
                    *(["verification_status"] if "verification_status" in frame.columns else []),
                ]
                display = results[columns].reset_index(drop=True)
                st.caption(f"{len(display)} matching record(s)")
                st.dataframe(display, width="stretch", hide_index=True)
                json_text = display.to_json(orient="records", force_ascii=False, indent=2)
                st.download_button(
                    "Export Filtered Data (JSON)",
                    data=json_text.encode("utf-8"),
                    file_name="filtered_satbara_records.json",
                    mime="application/json",
                    key="admin_filtered_json",
                )


@st.fragment(run_every="5s")
def render_admin_dashboard(section: str, lookup_frame: pd.DataFrame | None = None) -> None:
    frame, errors = load_saved_outputs()
    metrics_slot = st.empty()
    if section in ("Dashboard", "Filter & Search", "All Records"):
        if section == "Dashboard":
            st.subheader("Filter & Search Records")
        else:
            st.subheader(section)
        render_location_filter(frame)
    elif section == "Extract Satbara":
        if lookup_frame is not None:
            render_document_lookup(lookup_frame, "Extract Satbara")
            frame, errors = load_saved_outputs()
        else:
            st.info("Reference data is unavailable for document lookup.")
    elif section == "Users":
        st.subheader("Demo Access")
        user_email, _ = credentials_for("user")
        admin_email, _ = credentials_for("admin")
        st.info(
            f"User: `{user_email}` · Admin: `{admin_email}`"
        )
        st.caption("Passwords are not displayed in the dashboard.")
    elif section == "Reports":
        st.subheader("Reference Data Report")
        status = frame.get("verification_status", pd.Series("", index=frame.index))
        st.dataframe(
            status.value_counts().rename_axis("verification_status").reset_index(name="records"),
            width="stretch",
            hide_index=True,
        )

    with metrics_slot.container():
        render_admin_metrics(frame)
    if errors:
        with st.expander(f"Skipped {len(errors)} invalid JSON output(s)"):
            for error in errors:
                st.warning(error)


def main() -> None:
    st.set_page_config(
        page_title="Satbara OCR System",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    role = st.session_state.get("role")
    screen = st.session_state.get("screen", "home")
    if role in ("user", "admin") and screen == f"dashboard_{role}":
        section = render_sidebar(role)
        st.sidebar.markdown(
            '<div style="color:#c9c3e3;font-size:.8rem;margin-top:8px">'
            f'{"User" if role == "user" else "Admin"} access</div>',
            unsafe_allow_html=True,
        )
        if role == "user":
            reference = None
            if section == "Upload Document":
                try:
                    reference = load_reference()
                except FileNotFoundError:
                    pass
                except (OSError, pd.errors.ParserError, ValueError) as error:
                    st.error(f"Unable to load the reference data: {error}")
                    return
            render_user_dashboard(reference, section)
        else:
            render_dashboard_header("admin")
            lookup_reference = None
            if section == "Extract Satbara":
                try:
                    lookup_reference = load_reference()
                except FileNotFoundError:
                    pass
                except (OSError, pd.errors.ParserError, ValueError) as error:
                    st.error(f"Unable to load the reference data: {error}")
                    return
            render_admin_dashboard(section, lookup_reference)
    elif screen in ("login_user", "login_admin"):
        render_login("user" if screen == "login_user" else "admin")
    else:
        render_landing()


if __name__ == "__main__":
    main()
