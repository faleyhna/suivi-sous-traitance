import json
import os
import re
from datetime import date
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pypdfium2 as pdfium
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from pypdf import PdfReader
from rapidocr_onnxruntime import RapidOCR
from supabase import create_client
from dotenv import load_dotenv

st.set_page_config(page_title="Conformité Sous-traitants", layout="wide")

css = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
def get_secret(name: str) -> str:
    return os.getenv(name) or str(st.secrets.get(name, ""))

SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")

SESSION_FILE = Path(".supabase_session.json")

DOC_TYPE_CHOICES = {
    "KBIS": "kbis",
    "URSSAF": "urssaf",
    "DÉCENNALE": "decennale",
    "RC PRO": "rc_pro",
    "SALARIÉS ÉTRANGERS": "salaries_etrangers",
}

DOC_LABELS = {v: k for k, v in DOC_TYPE_CHOICES.items()}

DOC_KEYWORDS = {
    "urssaf": ["urssaf", "vigilance", "cotisations sociales", "sécurité sociale"],
    "decennale": ["décennale", "decennale", "rc pro", "responsabilité civile"],
    "kbis": ["kbis", "extrait k", "greffe", "rcs", "immatriculation"],
    "rc_pro": ["rc pro", "responsabilité civile professionnelle"],
    "salaries_etrangers": ["salariés étrangers", "salaries etrangers", "main d'œuvre étrangère"],
}

FR_MONTHS = {
    "janvier": 1, "fevrier": 2, "février": 2, "mars": 3, "avril": 4,
    "mai": 5, "juin": 6, "juillet": 7, "aout": 8, "août": 8,
    "septembre": 9, "octobre": 10, "novembre": 11,
    "decembre": 12, "décembre": 12,
}


def save_session(session):
    SESSION_FILE.write_text(
        json.dumps({
            "access_token": session.access_token,
            "refresh_token": session.refresh_token,
        }),
        encoding="utf-8",
    )


def restore_session():
    if not SESSION_FILE.exists():
        return None
    try:
        tokens = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        res = supabase.auth.set_session(
            tokens["access_token"],
            tokens["refresh_token"],
        )
        if res.session:
            save_session(res.session)
        return res.session
    except Exception:
        SESSION_FILE.unlink(missing_ok=True)
        return None


@st.cache_resource
def get_ocr():
    return RapidOCR()


def ocr_pil_image(img: Image.Image) -> str:
    result, _ = get_ocr()(np.array(img.convert("RGB")))
    if not result:
        return ""
    return "\n".join(line[1] for line in result)


def pdf_pages_to_ocr(pdf_bytes: bytes) -> str:
    doc = pdfium.PdfDocument(pdf_bytes)
    parts = []
    for idx in range(len(doc)):
        page = doc[idx]
        pil_img = page.render(scale=2).to_pil()
        parts.append(f"--- Page {idx + 1} (OCR) ---\n{ocr_pil_image(pil_img)}")
    return "\n\n".join(parts)


def find_all_dates(text: str) -> list[date]:
    found = []

    for d, m, y in re.findall(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b", text):
        try:
            found.append(date(int(y), int(m), int(d)))
        except ValueError:
            pass

    for y, m, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        try:
            found.append(date(int(y), int(m), int(d)))
        except ValueError:
            pass

    month_pattern = "|".join(FR_MONTHS.keys())
    for d, m_txt, y in re.findall(
        rf"\b(\d{{1,2}})(?:er)?\s+({month_pattern})\s+(\d{{4}})\b",
        text.lower(),
    ):
        try:
            found.append(date(int(y), FR_MONTHS[m_txt], int(d)))
        except ValueError:
            pass

    return sorted(set(found))


def detect_doc_type_key(text: str) -> str:
    lower = text.lower()
    for doc_key, words in DOC_KEYWORDS.items():
        if any(w in lower for w in words):
            return doc_key
    return "urssaf"


def detect_subcontractor_label(text: str, labels: list[str], subs: list[dict]) -> str | None:
    lower = text.lower()
    for s, label in zip(subs, labels):
        company = (s.get("company_name") or "").strip().lower()
        if company and company in lower:
            return label
    return None


def fr_date(value) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        value = date.fromisoformat(value)
    return value.strftime("%d/%m/%Y")


def badge(expires_at):
    if not expires_at:
        return "🔴 Manquant"
    days = (date.fromisoformat(expires_at) - today).days
    exp_fr = fr_date(expires_at)
    if days < 0:
        return f"🔴 Expirée — expire le <b>{exp_fr}</b>"
    if days <= 30:
        return f"🟠 Bientôt ({days} j) — expire le <b>{exp_fr}</b>"
    return f"🟢 OK — expire le <b>{exp_fr}</b>"


logo_path = Path(__file__).parent / "assets" / "logo.png"

col_logo, col_title = st.columns([1, 7], vertical_alignment="center")
with col_logo:
    if logo_path.exists():
        st.image(str(logo_path), width=76)
with col_title:
    st.markdown(
        """
        <div class="app-title">Suivi sous-traitance</div>
        <div class="app-subtitle">Pièces administratives, échéances et relances</div>
        """,
        unsafe_allow_html=True,
    )

if "session" not in st.session_state:
    st.session_state.session = restore_session()

if st.session_state.session is None:
    st.subheader("Connexion")
    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter")

    if submitted:
        try:
            res = supabase.auth.sign_in_with_password({"email": email, "password": password})
            st.session_state.session = res.session
            save_session(res.session)
            st.rerun()
        except Exception:
            st.error("Identifiants incorrects.")

    st.stop()

if st.session_state.session:
    supabase.postgrest.auth(st.session_state.session.access_token)


subs = supabase.table("subcontractors").select("*").execute().data
docs = supabase.table("compliance_docs").select("*").execute().data
contracts = supabase.table("contracts").select("*").execute().data
today = date.today()

tab_suivi, tab_ajout, tab_relances = st.tabs(["Suivi", "Scanner / Ajouter", "Relances"])

with tab_suivi:
   for s in subs:
        s_contracts = [c for c in contracts if c["subcontractor_id"] == s["id"]]
        s_docs = [d for d in docs if d["subcontractor_id"] == s["id"]]

        trade_txt = (s.get("trade") or "").strip()
        company_safe = escape(s["company_name"])
        header_txt = f"{company_safe} — {escape(trade_txt)}" if trade_txt else company_safe

        total_ht = sum(float(c.get("amount_ht") or 0) for c in s_contracts)
        total_fmt = f"{total_ht:,.2f}".replace(",", " ").replace(".", ",")

        if not s_contracts:
            contracts_html = '<div class="sub-muted">Aucun chantier</div>'
        else:
            rows = []
            for c in s_contracts:
                site = escape(c["site_name"])
                reason = (c.get("reason") or "").strip()
                meta = []
                if c.get("start_date"):
                    meta.append(fr_date(c["start_date"]))
                if c.get("amount_ht"):
                    amt = f"{float(c['amount_ht']):,.2f}".replace(",", " ").replace(".", ",")
                    meta.append(f"{amt} € HT")

                title_part = f"<b>{site}</b> — {escape(reason)}" if reason else f"<b>{site}</b>"
                meta_part = f'<span class="sub-meta">{" · ".join(meta)}</span>' if meta else ""
                rows.append(f'<div class="sub-row">{title_part}{meta_part}</div>')
            contracts_html = "".join(rows)

        if not s_docs:
            docs_html = '<div class="sub-muted">🔴 Aucune pièce enregistrée</div>'
        else:
            doc_rows = []
            for d in s_docs:
                doc_upper = DOC_LABELS.get(d["doc_type"], d["doc_type"].upper())
                eff_txt = (
                    f' <span class="sub-meta">Effet {fr_date(d["effective_at"])}</span>'
                    if d.get("effective_at")
                    else ""
                )
                doc_rows.append(
                    f'<div class="sub-row"><b>{doc_upper}</b> : {badge(d["expires_at"])}{eff_txt}</div>'
                )
            docs_html = "".join(doc_rows)

        st.markdown(
            f"""
            <div class="sub-card">
                <div class="sub-head">
                    <div class="sub-title">{header_txt}</div>
                    <div class="sub-total">Total contrats : <b>{total_fmt} € HT</b></div>
                </div>
                <div class="sub-grid">
                    <div class="sub-block">
                        <div class="sub-label">Chantiers ({len(s_contracts)})</div>
                        {contracts_html}
                    </div>
                    <div class="sub-block">
                        <div class="sub-label">Pièces entreprise</div>
                        {docs_html}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_ajout:
    st.subheader("Lire un PDF ou un scan")
    uploaded_file = st.file_uploader(
        "Choisis un fichier (PDF, PNG, JPG)",
        type=["pdf", "png", "jpg", "jpeg"],
    )

    full_text = ""

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        if uploaded_file.type == "application/pdf":
            reader = PdfReader(BytesIO(raw_bytes))
            st.info(f"PDF détecté — {len(reader.pages)} page(s)")
            extracted_text = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = page.extract_text() or ""
                extracted_text.append(f"--- Page {idx} ---\n{txt.strip()}")
            full_text = "\n\n".join(extracted_text)

            if len(re.sub(r"\s+", "", full_text)) < 40:
                with st.spinner("PDF scanné détecté, lecture OCR..."):
                    full_text = pdf_pages_to_ocr(raw_bytes)

            st.text_area("Texte extrait", full_text, height=220)
        else:
            img = Image.open(BytesIO(raw_bytes))
            st.image(img, caption=uploaded_file.name, use_container_width=True)
            with st.spinner("Lecture du scan..."):
                full_text = ocr_pil_image(img)
            st.text_area("Texte lu sur le scan", full_text, height=220)

    detected_dates = find_all_dates(full_text) if full_text else []
    default_eff = detected_dates[0] if detected_dates else date.today()
    default_exp = detected_dates[-1] if detected_dates else date.today()

    if detected_dates:
        st.caption("Dates repérées : " + " · ".join(fr_date(d) for d in detected_dates))

    detected_doc_key = detect_doc_type_key(full_text) if full_text else "urssaf"
    detected_doc_label = DOC_LABELS.get(detected_doc_key, "URSSAF")

    sub_options = (
        {
            f"{s['company_name']} ({s.get('trade') or 'Sans métier'})": s["id"]
            for s in subs
        }
        if subs
        else {}
    )
    sub_labels = list(sub_options.keys())
    detected_sub_label = (
        detect_subcontractor_label(full_text, sub_labels, subs)
        if (full_text and subs)
        else None
    )

    if subs:
        file_tag = uploaded_file.name if uploaded_file else "none"
        default_sub_idx = sub_labels.index(detected_sub_label) if detected_sub_label in sub_labels else 0
        doc_choice_keys = list(DOC_TYPE_CHOICES.keys())
        default_doc_idx = doc_choice_keys.index(detected_doc_label) if detected_doc_label in doc_choice_keys else 0

        with st.form("add_compliance_doc"):
            st.subheader("Ajouter ou mettre à jour une pièce de conformité")

            selected_label = st.selectbox(
                "Sous-traitant",
                sub_labels,
                index=default_sub_idx,
                key=f"sub_{file_tag}_{default_sub_idx}",
            )
            selected_doc_label = st.selectbox(
                "Type de pièce",
                doc_choice_keys,
                index=default_doc_idx,
                key=f"doctype_{file_tag}_{default_doc_idx}",
            )

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                effective_at = st.date_input(
                    "Date d'effet",
                    value=default_eff,
                    format="DD/MM/YYYY",
                    key=f"eff_{file_tag}_{len(detected_dates)}",
                )
            with col_d2:
                expires_at = st.date_input(
                    "Date d'expiration",
                    value=default_exp,
                    format="DD/MM/YYYY",
                    key=f"exp_{file_tag}_{len(detected_dates)}",
                )

            add_doc = st.form_submit_button("Enregistrer la pièce")

        if add_doc:
            if expires_at < effective_at:
                st.warning("La date d'expiration ne peut pas être avant la date d'effet.")
            else:
                sub_id = sub_options[selected_label]
                clean_type = DOC_TYPE_CHOICES[selected_doc_label]

                payload = {
                    "subcontractor_id": sub_id,
                    "doc_type": clean_type,
                    "effective_at": effective_at.isoformat(),
                    "expires_at": expires_at.isoformat(),
                }

                existing = (
                    supabase.table("compliance_docs")
                    .select("id")
                    .eq("subcontractor_id", sub_id)
                    .eq("doc_type", clean_type)
                    .execute()
                )

                if existing.data:
                    doc_id = existing.data[0]["id"]
                    supabase.table("compliance_docs").update(payload).eq("id", doc_id).execute()
                else:
                    supabase.table("compliance_docs").insert(payload).execute()

                st.rerun()

        with st.form("add_contract"):
            st.subheader("Ajouter un contrat à un sous-traitant existant")
            contract_sub_label = st.selectbox("Sous-traitant", sub_labels, key="contract_sub")
            existing_site_name = st.text_input("Chantier *", key="existing_site")
            existing_reason = st.text_input(
                "Objet / raison",
                placeholder="Ex : enlever des déchets",
                key="existing_reason",
            )
            cc1, cc2 = st.columns(2)
            with cc1:
                existing_start_date = st.date_input(
                    "Début", value=None, format="DD/MM/YYYY", key="existing_start"
                )
            with cc2:
                existing_amount_ht = st.number_input(
                    "Montant HT (€)", min_value=0.0, value=0.0, step=100.0, key="existing_amount"
                )
            add_contract = st.form_submit_button("Ajouter le contrat")

        if add_contract:
            if not existing_site_name.strip():
                st.warning("Indique le nom du chantier.")
            else:
                supabase.table("contracts").insert({
                    "subcontractor_id": sub_options[contract_sub_label],
                    "site_name": existing_site_name.strip(),
                    "reason": existing_reason.strip() or None,
                    "start_date": existing_start_date.isoformat() if existing_start_date else None,
                    "amount_ht": float(existing_amount_ht) if existing_amount_ht > 0 else None,
                }).execute()
                st.rerun()

    with st.form("add_subcontractor"):
        st.subheader("Nouveau sous-traitant")
        company_name = st.text_input("Entreprise")
        trade = st.text_input("Corps de métier")

        st.markdown("**1er contrat**")
        site_name = st.text_input("Chantier *")
        contract_reason = st.text_input("Objet / raison", placeholder="Ex : enlever des déchets")
        c1, c2 = st.columns(2)
        with c1:
            start_date = st.date_input("Début", value=None, format="DD/MM/YYYY")
        with c2:
            amount_ht = st.number_input("Montant HT (€)", min_value=0.0, value=0.0, step=100.0)

        add_sub = st.form_submit_button("Enregistrer")

    if add_sub:
        existing_names = {(s.get("company_name") or "").strip().lower() for s in subs}
        if not company_name.strip() or not trade.strip() or not site_name.strip():
            st.warning("Entreprise, métier et chantier sont obligatoires.")
        elif company_name.strip().lower() in existing_names:
            st.warning("Cette entreprise existe déjà : passe par « Ajouter un contrat ».")
        else:
            res = (
                supabase.table("subcontractors")
                .insert({"company_name": company_name.strip(), "trade": trade.strip()})
                .execute()
            )
            new_sub_id = res.data[0]["id"]

            supabase.table("contracts").insert({
                "subcontractor_id": new_sub_id,
                "site_name": site_name.strip(),
                "reason": contract_reason.strip() or None,
                "start_date": start_date.isoformat() if start_date else None,
                "amount_ht": float(amount_ht) if amount_ht > 0 else None,
            }).execute()

            st.rerun()

with tab_relances:
    sub_by_id = {s["id"]: s for s in subs}
    alert_items = []

    for d in docs:
        exp = d.get("expires_at")
        if not exp:
            continue
        days = (date.fromisoformat(exp) - today).days
        if days <= 30:
            sub = sub_by_id.get(d["subcontractor_id"], {})
            alert_items.append({
                "company": sub.get("company_name") or "Sous-traitant inconnu",
                "doc_label": DOC_LABELS.get(d["doc_type"], d["doc_type"].upper()),
                "expires_at": exp,
                "days": days,
            })

    alert_items.sort(key=lambda x: x["days"])

    st.subheader("Alertes et mail")

    if not alert_items:
        st.success("Aucune pièce expirée ou à échéance dans les 30 prochains jours.")
    else:
        recipients = {
            "Patron": os.getenv("BOSS_EMAIL", ""),
            "Secrétaire": os.getenv("SECRETARY_EMAIL", ""),
        }
        target_role = st.radio("Envoyer à", list(recipients.keys()), horizontal=True)
        to_email = st.text_input("Adresse mail", value=recipients[target_role])

        lines = []
        for item in alert_items:
            if item["days"] < 0:
                etat = f"expirée depuis {-item['days']} j"
            else:
                etat = f"expire dans {item['days']} j"
            lines.append(
                f"- {item['company']} — {item['doc_label']} ({etat}, le {fr_date(item['expires_at'])})"
            )

        subject = f"[Sous-traitance] {len(alert_items)} pièce(s) à renouveler"
        body = (
            "Bonjour,\n\n"
            "Voici les pièces sous-traitants expirées ou qui arrivent bientôt à échéance :\n\n"
            + "\n".join(lines)
            + "\n\nIl faut relancer les sous-traitants concernés pour récupérer les versions à jour.\n"
        )

        st.text_input("Objet", value=subject, disabled=True)
        st.text_area("Message prêt à envoyer", value=body, height=190)

        mailto_url = (
            f"mailto:{quote(to_email.strip())}"
            f"?subject={quote(subject)}"
            f"&body={quote(body)}"
        )
        if to_email.strip():
            st.link_button("Ouvrir le mail prêt", mailto_url)
        else:
            st.warning("Renseigne une adresse mail pour ouvrir le brouillon.")