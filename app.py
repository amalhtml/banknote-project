"""Banknote Authentication: modern minimalist fintech Streamlit app.
Run with:  streamlit run app.py
"""
from datetime import datetime
import html
import math

import altair as alt
import pandas as pd
import streamlit as st

from common import FEATURES, FEATURE_HELP, input_bounds, load_artifacts, predict, validate_inputs

st.set_page_config(
    page_title="Banknote Authentication",
    page_icon=":material/payments:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

KEYS = {f: f"in_{f}" for f in FEATURES}

# Subtle inline thin line-art SVG icons (1.6px stroke)
ICON_BRAND = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="2.5" y="6" width="19" height="12" rx="3"/>'
    '<circle cx="12" cy="12" r="2.75"/>'
    '<path d="M6.5 12h.01M17.5 12h.01"/>'
    '</svg>'
)
ICON_ALERT = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9.5"/>'
    '<path d="M12 7.5v5.5M12 16.5h.01"/>'
    '</svg>'
)
ICON_CHECK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M20 6.5 9.5 17 4 11.5"/>'
    '</svg>'
)
ICON_SHIELD = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3 4.5 6v6c0 4.6 3.2 8.2 7.5 9 4.3-.8 7.5-4.4 7.5-9V6L12 3Z"/>'
    '</svg>'
)
ICON_EMPTY = (
    '<svg width="44" height="44" viewBox="0 0 48 48" fill="none" stroke="#0A0A0A" '
    'stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="24" cy="24" r="19" stroke-opacity="0.16"/>'
    '<circle cx="24" cy="24" r="11" stroke-dasharray="3 4" stroke-opacity="0.45"/>'
    '<path d="M20 24h8M24 20v8"/>'
    '</svg>'
)
FEATURE_ICONS = {
    "variance": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 16c3-8 6 8 9 0s6 4 9-8"/></svg>'
    ),
    "skewness": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 19c4 0 5-14 8-14s4 14 10 14"/></svg>'
    ),
    "curtosis": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 19h4l5-14 5 14h4"/></svg>'
    ),
    "entropy": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg>'
    ),
}

HERO_ART_SVG = """
<svg class="hero-art" viewBox="0 0 360 220" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <radialGradient id="holoA" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#EAE4F5" stop-opacity="0.34"/>
      <stop offset="55%" stop-color="#D5EBE7" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#0A0A0A" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EAE4F5" stop-opacity="0.55"/>
      <stop offset="50%" stop-color="#D5EBE7" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0.08"/>
    </linearGradient>
  </defs>
  <circle cx="258" cy="108" r="108" fill="url(#holoA)"/>
  <circle cx="258" cy="108" r="88" stroke="url(#ringGrad)" stroke-width="1.2"/>
  <circle cx="258" cy="108" r="62" stroke="rgba(255,255,255,0.22)" stroke-width="1"/>
  <circle cx="258" cy="108" r="34" stroke="rgba(234,228,245,0.32)" stroke-width="1" stroke-dasharray="3 5"/>
  <circle cx="196" cy="46" r="4" fill="#EAE4F5" fill-opacity="0.9"/>
  <circle cx="322" cy="166" r="3.5" fill="#D5EBE7" fill-opacity="0.9"/>
</svg>
"""

DESIGN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --canvas: #FFFFFF;
    --ink: #0A0A0A;
    --muted: #6B7280;
    --border: #E8EAEE;
    --lavender: #EAE4F5;
    --mint: #D5EBE7;
    --gray: #F5F6F8;
    --radius-lg: 26px;
    --radius-md: 20px;
}

/* Force crisp white light canvas & geometric sans typography */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--canvas) !important;
    color: var(--ink) !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* Hide default Streamlit sidebar & chrome for clean fintech web feel */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
footer {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0.5rem !important;
    pointer-events: none;
}
[data-testid="stToolbar"] {
    display: none !important;
}

div.block-container {
    max-width: 820px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

h1, h2, h3, h4, .section-heading {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.03em !important;
}
p, span, label, div {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* ---------- Top Navigation Bar ---------- */
.st-key-top_nav {
    border-bottom: 1px solid #F0F1F4;
    padding-bottom: 0.85rem;
    margin-bottom: 1.35rem;
}
.brand-lockup {
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    color: #0A0A0A;
    font-weight: 700;
    font-size: 0.98rem;
    letter-spacing: -0.02em;
    padding-top: 0.35rem;
}
.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 9999px;
    background: #0A0A0A;
    color: #FFFFFF;
}

/* ---------- Unified Full-Pill Button Hierarchy ---------- */
div.stButton > button {
    border-radius: 9999px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: -0.01em !important;
    padding: 0.62rem 1.25rem !important;
    min-height: 44px !important;
    box-shadow: none !important;
    transition: transform 0.12s ease, background-color 0.15s ease, border-color 0.15s ease !important;
}
div.stButton > button:active {
    transform: translateY(1px);
}
div.stButton > button[kind="primary"] {
    background-color: #0A0A0A !important;
    border: 1px solid #0A0A0A !important;
    color: #FFFFFF !important;
}
div.stButton > button[kind="primary"]:hover {
    background-color: #232323 !important;
    border-color: #232323 !important;
}
div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCDEE4 !important;
    color: #0A0A0A !important;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: #F5F6F8 !important;
    border-color: #C4C8D0 !important;
}

/* Nav pill overrides (smaller sleek height) */
.st-key-top_nav div.stButton > button {
    min-height: 36px !important;
    padding: 0.35rem 0.9rem !important;
    font-size: 0.82rem !important;
}
.st-key-top_nav div.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: #6B7280 !important;
}
.st-key-top_nav div.stButton > button[kind="secondary"]:hover {
    background-color: #F5F6F8 !important;
    color: #0A0A0A !important;
}

/* Pastel secondary action pills on Input screen */
.st-key-btn_sample_auth div.stButton > button {
    background-color: #D5EBE7 !important;
    border: 1px solid #C2E0DA !important;
    color: #0A0A0A !important;
}
.st-key-btn_sample_auth div.stButton > button:hover {
    background-color: #C4E3DD !important;
    border-color: #B1D6CE !important;
}
.st-key-btn_sample_inauth div.stButton > button {
    background-color: #EAE4F5 !important;
    border: 1px solid #DCD2EE !important;
    color: #0A0A0A !important;
}
.st-key-btn_sample_inauth div.stButton > button:hover {
    background-color: #DDD4EE !important;
    border-color: #CFC3E6 !important;
}
.st-key-btn_clear div.stButton > button {
    background-color: #FFFFFF !important;
    border: 1px solid #DCDEE4 !important;
    color: #0A0A0A !important;
}
.st-key-btn_predict_another div.stButton > button {
    min-height: 50px !important;
    font-size: 0.95rem !important;
}

/* ---------- Hero Header (Jet-Black + Thin Line Circles + Holographic Accent) ---------- */
.hero-card {
    position: relative;
    overflow: hidden;
    background: #0A0A0A;
    color: #FFFFFF;
    border-radius: 28px;
    padding: 2.25rem 2.3rem;
    margin-bottom: 1.75rem;
}
.hero-card.compact {
    padding: 1.85rem 2.1rem;
    margin-bottom: 1.35rem;
}
.hero-art {
    position: absolute;
    right: -20px;
    top: -12px;
    width: 340px;
    height: 220px;
    pointer-events: none;
}
.hero-content {
    position: relative;
    z-index: 2;
    max-width: 500px;
}
.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #EAE4F5;
    border-radius: 9999px;
    padding: 0.28rem 0.78rem;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-bottom: 1rem;
}
.hero-title {
    margin: 0 0 0.6rem 0;
    color: #FFFFFF !important;
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.1;
}
.hero-subtitle {
    margin: 0;
    color: rgba(255, 255, 255, 0.72);
    font-size: 0.96rem;
    line-height: 1.55;
    font-weight: 400;
}

/* ---------- Section Heading ---------- */
.section-heading {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0A0A0A;
    margin: 0.25rem 0 0.25rem 0;
    letter-spacing: -0.03em;
}
.section-caption {
    font-size: 0.88rem;
    color: #6B7280;
    margin: 0 0 1rem 0;
}

/* ---------- Pastel Rounded Input Cards ---------- */
.st-key-card_variance,
.st-key-card_skewness,
.st-key-card_curtosis,
.st-key-card_entropy {
    border-radius: 22px !important;
    padding: 1.1rem 1.2rem 1.2rem 1.2rem !important;
    margin-bottom: 0.75rem !important;
    border: 1px solid rgba(10, 10, 10, 0.05) !important;
}
.st-key-card_variance {
    background-color: #D5EBE7 !important;
}
.st-key-card_skewness {
    background-color: #EAE4F5 !important;
}
.st-key-card_curtosis {
    background-color: #F5F6F8 !important;
}
.st-key-card_entropy {
    background-color: #F5F6F8 !important;
}

.feat-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #0A0A0A;
    opacity: 0.75;
    margin-bottom: 0.1rem;
    letter-spacing: -0.01em;
}

/* Number input widget styling inside pastel cards */
div[data-testid="stNumberInput"] label p {
    font-size: 0.96rem !important;
    font-weight: 700 !important;
    color: #0A0A0A !important;
    letter-spacing: -0.02em !important;
}
div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"],
div[data-testid="stNumberInput"] > div > div {
    background-color: #FFFFFF !important;
    border: 1px solid rgba(10, 10, 10, 0.10) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
}
div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within {
    border-color: #0A0A0A !important;
    box-shadow: 0 0 0 2px rgba(10, 10, 10, 0.08) !important;
}
div[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #0A0A0A !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    font-variant-numeric: tabular-nums !important;
}
div[data-testid="stNumberInput"] input::placeholder {
    color: #9CA3AF !important;
    font-weight: 400 !important;
}
div[data-testid="stNumberInput"] button {
    background-color: #FFFFFF !important;
    color: #0A0A0A !important;
    border: none !important;
}
div[data-testid="stNumberInput"] button:hover {
    background-color: #F5F6F8 !important;
}

/* Tooltip (?) styling */
div[data-testid="stTooltipIcon"] button svg,
div[data-testid="stTooltipHoverTarget"] svg {
    color: #4B5563 !important;
    stroke: #4B5563 !important;
}

/* ---------- Rounded Feedback Banners ---------- */
.feedback-card {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    border-radius: 20px;
    padding: 0.95rem 1.2rem;
    margin: 0.85rem 0;
    font-size: 0.89rem;
    line-height: 1.5;
}
.feedback-card.error {
    background-color: #FBEFEF;
    border: 1px solid #F2D0D0;
    color: #7F232E;
}
.feedback-card.warning {
    background-color: #FDF5E6;
    border: 1px solid #F1DEC0;
    color: #7A4F0B;
}
.feedback-icon {
    flex-shrink: 0;
    margin-top: 2px;
}
.feedback-list {
    margin: 0.2rem 0 0 0;
    padding-left: 1.1rem;
}

/* ---------- Status Badge Pills ---------- */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    border-radius: 9999px;
    padding: 0.34rem 0.9rem;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}
.status-badge.authentic {
    background-color: #D5EBE7;
    color: #0F4B41;
}
.status-badge.inauthentic {
    background-color: #EAE4F5;
    color: #3D2468;
}
.status-badge.neutral {
    background-color: #F5F6F8;
    color: #0A0A0A;
}

/* ---------- Results Screen: Radial Gauge Card ---------- */
.gauge-card {
    position: relative;
    overflow: hidden;
    background: #FFFFFF;
    border: 1px solid #ECEEF2;
    border-radius: 26px;
    padding: 1.75rem 1.5rem 1.65rem 1.5rem;
    text-align: center;
    margin: 0.85rem 0 1.15rem 0;
}
.gauge-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
.gauge-caption {
    margin-top: 0.5rem;
    font-size: 0.9rem;
    color: #6B7280;
}
.gauge-caption strong {
    color: #0A0A0A;
}

/* ---------- Pastel Probability Cards ---------- */
.prob-card {
    border-radius: 22px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1.15rem;
}
.prob-card.mint {
    background-color: #D5EBE7;
}
.prob-card.lavender {
    background-color: #EAE4F5;
}
.prob-card.gray {
    background-color: #F5F6F8;
}
.prob-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
}
.prob-label {
    font-size: 0.84rem;
    font-weight: 600;
    color: #374151;
}
.prob-icon-pill {
    width: 30px;
    height: 30px;
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.72);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #0A0A0A;
}
.prob-value {
    font-size: 2rem;
    font-weight: 800;
    color: #0A0A0A;
    letter-spacing: -0.04em;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}
.prob-sub {
    font-size: 0.8rem;
    color: #4B5563;
    margin-top: 0.35rem;
}

/* ---------- Chart & Table Rounded Cards ---------- */
.st-key-chart_card {
    background-color: #F5F6F8 !important;
    border: 1px solid #ECEEF2 !important;
    border-radius: 24px !important;
    padding: 1.25rem 1.35rem 0.9rem 1.35rem !important;
    margin-bottom: 1.15rem !important;
}
.panel-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0A0A0A;
    letter-spacing: -0.02em;
    margin: 0 0 0.25rem 0;
}
.panel-sub {
    font-size: 0.82rem;
    color: #6B7280;
    margin: 0 0 0.85rem 0;
}

.table-card {
    background-color: #FFFFFF;
    border: 1px solid #E8EAEE;
    border-radius: 24px;
    padding: 1.25rem 1.4rem 0.75rem 1.4rem;
    margin-bottom: 1.35rem;
    overflow: hidden;
}
.fintech-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.92rem;
}
.fintech-table thead th {
    background-color: #F5F6F8;
    color: #6B7280;
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.7rem 0.95rem;
    text-align: right;
}
.fintech-table thead th:first-child {
    text-align: left;
    border-radius: 12px 0 0 12px;
}
.fintech-table thead th:last-child {
    border-radius: 0 12px 12px 0;
}
.fintech-table tbody td {
    padding: 0.85rem 0.95rem;
    border-bottom: 1px solid #F1F2F5;
    text-align: right;
    color: #0A0A0A;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}
.fintech-table tbody td:first-child {
    text-align: left;
    font-weight: 600;
    color: #0A0A0A;
}
.fintech-table tbody td.zscore {
    color: #4B5563;
    font-weight: 500;
}
.fintech-table tbody tr:last-child td {
    border-bottom: none;
}

/* ---------- Empty State Card ---------- */
.empty-card {
    background-color: #F5F6F8;
    border: 1px dashed #D5D8DF;
    border-radius: 26px;
    padding: 3rem 2rem;
    text-align: center;
    margin: 1rem 0 1.25rem 0;
}
.empty-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: #0A0A0A;
    letter-spacing: -0.02em;
    margin: 0.85rem 0 0.4rem 0;
}
.empty-text {
    font-size: 0.92rem;
    color: #6B7280;
    max-width: 380px;
    margin: 0 auto;
    line-height: 1.55;
}

/* ---------- Info Card (Model Info Screen) ---------- */
.info-card {
    background-color: #FFFFFF;
    border: 1px solid #E8EAEE;
    border-radius: 24px;
    padding: 1.4rem 1.55rem;
    margin-bottom: 1.15rem;
}
.info-card p {
    color: #4B5563;
    font-size: 0.92rem;
    line-height: 1.65;
    margin: 0.4rem 0 0 0;
}
.meta-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.65rem 0;
    border-bottom: 1px solid #F1F2F5;
    font-size: 0.9rem;
}
.meta-row:last-child {
    border-bottom: none;
    padding-bottom: 0.1rem;
}
.meta-k {
    color: #6B7280;
}
.meta-v {
    color: #0A0A0A;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

/* ---------- Spinner Tint ---------- */
div[data-testid="stSpinner"] > div {
    color: #0A0A0A !important;
}
</style>
"""

st.markdown(DESIGN_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_artifacts():
    return load_artifacts()  # loaded once; the model is never retrained here


try:
    model, scaler, meta = get_artifacts()
except FileNotFoundError:
    st.markdown(
        f'<div class="feedback-card error">'
        f'<span class="feedback-icon">{ICON_ALERT}</span>'
        f'<div><strong>Model files not found.</strong> Run <code>python train.py</code> first to generate the saved model and scaler in <code>model/</code>.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# ---------- State helpers ----------
def init_state():
    if "saved_inputs" not in st.session_state:
        st.session_state["saved_inputs"] = {f: None for f in FEATURES}
    if "sample_idx" not in st.session_state:
        st.session_state["sample_idx"] = {"Authentic": 0, "Inauthentic": 0}
    if "history" not in st.session_state:
        st.session_state["history"] = []


def sync_input(feat: str):
    st.session_state["saved_inputs"][feat] = st.session_state.get(KEYS[feat])


def load_sample(label: str):
    candidates = [s for s in meta["samples"] if s["true_label"] == label]
    idx = st.session_state["sample_idx"][label] % len(candidates)
    sample = candidates[idx]
    st.session_state["sample_idx"][label] = idx + 1
    for f in FEATURES:
        val = round(sample["features"][f], 4)
        st.session_state["saved_inputs"][f] = val
        st.session_state[KEYS[f]] = val
    st.session_state.pop("result", None)


def clear_inputs():
    for f in FEATURES:
        st.session_state["saved_inputs"][f] = None
        st.session_state[KEYS[f]] = None
    st.session_state.pop("result", None)


# ---------- Shared Top Navigation Bar ----------
def render_top_nav(active: str):
    with st.container(key="top_nav"):
        brand_col, spacer, n1, n2, n3, n4 = st.columns(
            [2.4, 0.3, 0.85, 0.9, 0.9, 1.05], vertical_alignment="center"
        )
        with brand_col:
            st.markdown(
                f'<div class="brand-lockup">'
                f'<span class="brand-mark">{ICON_BRAND}</span>'
                f'<span>Banknote Auth</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        if n1.button("Input", key=f"nav_input_{active}", type="primary" if active == "input" else "secondary", width="stretch"):
            if active != "input":
                st.switch_page(input_page)
        if n2.button("Results", key=f"nav_results_{active}", type="primary" if active == "results" else "secondary", width="stretch"):
            if active != "results":
                st.switch_page(results_page)
        if n3.button("History", key=f"nav_history_{active}", type="primary" if active == "history" else "secondary", width="stretch"):
            if active != "history":
                st.switch_page(history_page)
        if n4.button("Model Info", key=f"nav_model_{active}", type="primary" if active == "model" else "secondary", width="stretch"):
            if active != "model":
                st.switch_page(model_page)


# ---------- Reusable Visual Components ----------
def render_radial_gauge(label: str, confidence: float) -> str:
    p = max(0.0, min(1.0, float(confidence)))
    cx, cy, r = 130.0, 128.0, 92.0
    start_deg, sweep_deg = 150.0, 240.0
    end_deg = start_deg + sweep_deg
    theta_deg = start_deg + sweep_deg * p

    def pt(deg: float):
        rad = math.radians(deg)
        return cx + r * math.cos(rad), cy + r * math.sin(rad)

    sx, sy = pt(start_deg)
    ex, ey = pt(end_deg)
    dx, dy = pt(theta_deg)

    arc_length = r * math.radians(sweep_deg)
    dash_offset = arc_length * (1.0 - p)
    arc_path = f"M {sx:.2f} {sy:.2f} A {r:.2f} {r:.2f} 0 1 1 {ex:.2f} {ey:.2f}"

    is_auth = label == "Authentic"
    badge_cls = "authentic" if is_auth else "inauthentic"
    grad_start = "#B6E2DA" if is_auth else "#D6CCF0"
    grad_end = "#5BB5A2" if is_auth else "#8D75C7"
    safe_label = html.escape(label)

    return f"""
    <div class="gauge-card">
      <div class="gauge-wrap">
        <svg width="260" height="205" viewBox="0 0 260 205" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Prediction confidence {p:.2%}">
          <defs>
            <linearGradient id="gaugeGrad" x1="0%" y1="100%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="{grad_start}"/>
              <stop offset="100%" stop-color="{grad_end}"/>
            </linearGradient>
          </defs>
          <!-- Soft outer hairline orbit -->
          <circle cx="{cx:.0f}" cy="{cy:.0f}" r="112" fill="none" stroke="#0A0A0A" stroke-opacity="0.06" stroke-width="1"/>
          <!-- Track -->
          <path d="{arc_path}" fill="none" stroke="#EFEFF4" stroke-width="18" stroke-linecap="round"/>
          <!-- Active confidence arc -->
          <path d="{arc_path}" fill="none" stroke="url(#gaugeGrad)" stroke-width="18" stroke-linecap="round"
                stroke-dasharray="{arc_length:.2f}" stroke-dashoffset="{dash_offset:.2f}"/>
          <!-- Jet-black indicator dot at tip -->
          <circle cx="{dx:.2f}" cy="{dy:.2f}" r="9.5" fill="#0A0A0A" stroke="#FFFFFF" stroke-width="3.5"/>
          <!-- Center readout -->
          <text x="{cx:.0f}" y="110" text-anchor="middle" fill="#6B7280" font-size="11.5" font-weight="600" letter-spacing="0.06em">CONFIDENCE</text>
          <text x="{cx:.0f}" y="145" text-anchor="middle" fill="#0A0A0A" font-size="38" font-weight="800" letter-spacing="-0.04em">{p:.2%}</text>
        </svg>
        <div style="margin-top: -12px;">
          <span class="status-badge {badge_cls}">{ICON_CHECK if is_auth else ICON_ALERT} {safe_label}</span>
        </div>
        <div class="gauge-caption">
          Predicted class: <strong>{safe_label}</strong> &middot; MLP confidence score <strong>{p:.2%}</strong>
        </div>
      </div>
    </div>
    """


def render_probability_chart(probs: dict):
    order = ["Authentic", "Inauthentic"]
    df = pd.DataFrame(
        [{"Class": k, "Probability": probs[k]} for k in order if k in probs]
    )
    color_scale = alt.Scale(
        domain=["Authentic", "Inauthentic"],
        range=["#7CC4B6", "#B3A1DA"],
    )
    base = alt.Chart(df).encode(
        x=alt.X(
            "Class:N",
            sort=order,
            axis=alt.Axis(
                title=None,
                labelAngle=0,
                labelColor="#0A0A0A",
                labelFont="Plus Jakarta Sans",
                labelFontSize=12,
                labelFontWeight=600,
                labelPadding=8,
                tickSize=0,
                domainColor="#E5E7EB",
            ),
        ),
        y=alt.Y(
            "Probability:Q",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(
                title=None,
                format=".0%",
                tickCount=5,
                labelColor="#6B7280",
                labelFont="Plus Jakarta Sans",
                labelFontSize=11,
                gridColor="#E5E7EB",
                domain=False,
                tickSize=0,
            ),
        ),
    )
    bars = base.mark_bar(cornerRadiusTopLeft=14, cornerRadiusTopRight=14, size=68).encode(
        color=alt.Color("Class:N", scale=color_scale, legend=None),
        tooltip=[
            alt.Tooltip("Class:N", title="Class"),
            alt.Tooltip("Probability:Q", title="Probability", format=".2%"),
        ],
    )
    labels = base.mark_text(
        dy=-10,
        color="#0A0A0A",
        font="Plus Jakarta Sans",
        fontSize=13,
        fontWeight=700,
    ).encode(text=alt.Text("Probability:Q", format=".2%"))

    chart = (
        (bars + labels)
        .properties(height=210, background="transparent")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")


# ---------- Screen 1: Feature Input (/) ----------
def input_view():
    init_state()
    render_top_nav("input")

    # Restore previously entered values when returning from another screen
    for f in FEATURES:
        if KEYS[f] not in st.session_state:
            st.session_state[KEYS[f]] = st.session_state["saved_inputs"][f]

    # Jet-black rounded hero header with subtle thin-line circle & holographic accents
    st.markdown(
        f'<div class="hero-card">'
        f'{HERO_ART_SVG}'
        f'<div class="hero-content">'
        f'<div class="hero-eyebrow">{ICON_SHIELD} Neural Network &middot; UCI Banknote</div>'
        f'<h1 class="hero-title">Banknote Authentication</h1>'
        f'<p class="hero-subtitle">Enter the four features extracted from a banknote image '
        f'to predict whether it is Authentic or Inauthentic.</p>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">1. Enter feature values</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Wavelet-transformed image metrics in numerical form. Hover over <strong>?</strong> for details.</div>',
        unsafe_allow_html=True,
    )

    # 2x2 grid of softly tinted rounded input cards
    row1 = st.columns(2, gap="medium")
    row2 = st.columns(2, gap="medium")
    grid_slots = [row1[0], row1[1], row2[0], row2[1]]
    tag_labels = {
        "variance": "Signal spread",
        "skewness": "Distribution tilt",
        "curtosis": "Tail sharpness",
        "entropy": "Image complexity",
    }

    for slot, feat in zip(grid_slots, FEATURES):
        lo, hi, hard_lo, hard_hi = input_bounds(meta, feat)
        with slot:
            with st.container(key=f"card_{feat}"):
                st.markdown(
                    f'<div class="feat-tag">{FEATURE_ICONS[feat]} {tag_labels[feat]}</div>',
                    unsafe_allow_html=True,
                )
                st.number_input(
                    feat.capitalize(),
                    min_value=float(hard_lo),
                    max_value=float(hard_hi),
                    value=None,
                    step=0.1,
                    format="%.4f",
                    key=KEYS[feat],
                    on_change=sync_input,
                    args=(feat,),
                    placeholder=f"typical range {lo:.1f} to {hi:.1f}",
                    help=f"{FEATURE_HELP[feat]}. Training range: {lo:.2f} to {hi:.2f}.",
                )

    st.write("")
    b1, b2, b3, b4 = st.columns([1.05, 1.25, 1.38, 0.85], gap="small")
    with b1:
        predict_clicked = st.button("Predict", key="btn_predict", type="primary", width="stretch")
    with b2:
        st.button("Sample: Authentic", key="btn_sample_auth", on_click=load_sample, args=("Authentic",), width="stretch")
    with b3:
        st.button("Sample: Inauthentic", key="btn_sample_inauth", on_click=load_sample, args=("Inauthentic",), width="stretch")
    with b4:
        st.button("Clear", key="btn_clear", on_click=clear_inputs, width="stretch")

    if predict_clicked:
        raw = {f: st.session_state.get(KEYS[f]) for f in FEATURES}
        st.session_state["saved_inputs"] = dict(raw)
        errors, warns, clean = validate_inputs(raw, meta)
        if errors:
            st.session_state.pop("result", None)
            items = "".join(f"<li>{html.escape(e)}</li>" for e in errors)
            st.markdown(
                f'<div class="feedback-card error">'
                f'<span class="feedback-icon">{ICON_ALERT}</span>'
                f'<div><strong>Please check your inputs</strong>'
                f'<ul class="feedback-list">{items}</ul></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Running MLP prediction…"):
                label, probs, scaled = predict(model, scaler, meta, clean)
            st.session_state["saved_inputs"] = dict(clean)
            scaled_dict = {f: float(v) for f, v in zip(FEATURES, scaled)}
            st.session_state["result"] = {
                "label": label,
                "probs": probs,
                "inputs": clean,
                "scaled": scaled_dict,
                "warnings": warns,
            }
            st.session_state["history"].insert(
                0,
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "label": label,
                    "confidence": float(probs[label]),
                    "inputs": dict(clean),
                },
            )
            st.session_state["history"] = st.session_state["history"][:12]
            st.switch_page(results_page)


# ---------- Screen 2: Prediction Results (/results) ----------
def results_view():
    init_state()
    render_top_nav("results")

    result = st.session_state.get("result")
    if not result or "scaled" not in result:
        st.markdown('<div class="section-heading">2. Prediction</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="empty-card">'
            f'{ICON_EMPTY}'
            f'<div class="empty-title">No prediction yet</div>'
            f'<p class="empty-text">Enter four extracted banknote features on the input screen '
            f'to view confidence scoring, probabilities, and scaled values.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        c_left, c_mid, c_right = st.columns([1.2, 1.3, 1.2])
        with c_mid:
            if st.button("Go to Feature Input", type="primary", width="stretch"):
                st.switch_page(input_page)
        return

    # Minimalist white header row with Back to Inputs
    h_left, h_right = st.columns([1.15, 2.5], vertical_alignment="center")
    with h_left:
        if st.button("← Back to Inputs", key="btn_back_top", type="secondary"):
            st.switch_page(input_page)
    with h_right:
        label = result["label"]
        badge_cls = "authentic" if label == "Authentic" else "inauthentic"
        st.markdown(
            f'<div style="text-align:right;">'
            f'<span class="status-badge {badge_cls}">Result &middot; {html.escape(label)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="section-heading">2. Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Confidence score, class probabilities, and standardized feature breakdown.</div>',
        unsafe_allow_html=True,
    )

    probs = result["probs"]
    entered = result["inputs"]
    scaled = result["scaled"]
    warns = result["warnings"]
    conf = probs[label]

    # Centered circular radial gauge / arc
    st.markdown(render_radial_gauge(label, conf), unsafe_allow_html=True)

    # Soft out-of-range warnings in rounded pastel card
    for w in warns:
        st.markdown(
            f'<div class="feedback-card warning">'
            f'<span class="feedback-icon">{ICON_ALERT}</span>'
            f'<div><strong>Input range note:</strong> {html.escape(w)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Side-by-side pastel probability cards
    p_left, p_right = st.columns(2, gap="medium")
    with p_left:
        p_auth = probs.get("Authentic", 0.0)
        st.markdown(
            f'<div class="prob-card mint">'
            f'<div class="prob-card-top">'
            f'<span class="prob-label">P(Authentic)</span>'
            f'<span class="prob-icon-pill">{ICON_CHECK}</span>'
            f'</div>'
            f'<div class="prob-value">{p_auth:.2%}</div>'
            f'<div class="prob-sub">Class 0 &middot; Genuine banknote</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with p_right:
        p_inauth = probs.get("Inauthentic", 0.0)
        st.markdown(
            f'<div class="prob-card lavender">'
            f'<div class="prob-card-top">'
            f'<span class="prob-label">P(Inauthentic)</span>'
            f'<span class="prob-icon-pill">{ICON_ALERT}</span>'
            f'</div>'
            f'<div class="prob-value">{p_inauth:.2%}</div>'
            f'<div class="prob-sub">Class 1 &middot; Forged banknote</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Clean rounded probability bar chart card
    with st.container(key="chart_card"):
        st.markdown('<div class="panel-title">Probability Comparison</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-sub">Model output probability for each class (0%–100%)</div>', unsafe_allow_html=True)
        render_probability_chart(probs)

    # Clean rounded Input and scaled values table card
    rows_html = "".join(
        f'<tr>'
        f'<td>{html.escape(feat)}</td>'
        f'<td>{entered[feat]:.4f}</td>'
        f'<td class="zscore">{scaled[feat]:.4f}</td>'
        f'</tr>'
        for feat in FEATURES
    )
    st.markdown(
        f'<div class="table-card">'
        f'<div class="panel-title">Input and scaled values</div>'
        f'<div class="panel-sub" style="margin-bottom:0.9rem;">Raw user inputs alongside z-score standardized values passed to the MLP scaler</div>'
        f'<table class="fintech-table">'
        f'<thead><tr><th>Feature</th><th>Input</th><th>Scaled (z-score)</th></tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Bottom full-width jet-black pill Predict Another button
    if st.button("Predict Another", key="btn_predict_another", type="primary", width="stretch"):
        st.switch_page(input_page)


# ---------- Screen 3: Session History (/history) ----------
def history_view():
    init_state()
    render_top_nav("history")

    st.markdown('<div class="section-heading">Prediction History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Recent banknote checks performed during this session.</div>',
        unsafe_allow_html=True,
    )

    history = st.session_state.get("history", [])
    if not history:
        st.markdown(
            f'<div class="empty-card">'
            f'{ICON_EMPTY}'
            f'<div class="empty-title">No predictions logged yet</div>'
            f'<p class="empty-text">Each time you run a prediction, it appears here so you can '
            f'compare confidence scores across samples.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        c_left, c_mid, c_right = st.columns([1.2, 1.3, 1.2])
        with c_mid:
            if st.button("Make a Prediction", type="primary", width="stretch"):
                st.switch_page(input_page)
        return

    rows_html = ""
    for item in history:
        badge_cls = "authentic" if item["label"] == "Authentic" else "inauthentic"
        inp = item["inputs"]
        rows_html += (
            f'<tr>'
            f'<td><span class="status-badge {badge_cls}" style="padding:0.2rem 0.65rem;font-size:0.76rem;">'
            f'{html.escape(item["label"])}</span></td>'
            f'<td>{item["confidence"]:.2%}</td>'
            f'<td class="zscore">{inp["variance"]:.2f}, {inp["skewness"]:.2f}, {inp["curtosis"]:.2f}, {inp["entropy"]:.2f}</td>'
            f'<td class="zscore">{html.escape(item["time"])}</td>'
            f'</tr>'
        )

    st.markdown(
        f'<div class="table-card">'
        f'<table class="fintech-table">'
        f'<thead><tr><th>Class</th><th>Confidence</th><th>Features (V, S, C, E)</th><th>Time</th></tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([2.2, 1.0])
    with c2:
        if st.button("Clear History", type="secondary", width="stretch"):
            st.session_state["history"] = []
            st.rerun()


# ---------- Screen 4: Model Info (/model) ----------
def model_view():
    init_state()
    render_top_nav("model")

    tm = meta["test_metrics"]
    layers = tuple(meta["final_params"]["hidden_layer_sizes"])
    activation = meta["final_params"]["activation"]

    st.markdown(
        f'<div class="hero-card compact">'
        f'{HERO_ART_SVG}'
        f'<div class="hero-content">'
        f'<div class="hero-eyebrow">{ICON_SHIELD} Active Saved Model</div>'
        f'<h1 class="hero-title" style="font-size:1.85rem;">{html.escape(meta["final_config"])} MLP Classifier</h1>'
        f'<p class="hero-subtitle">Loaded once from disk with its fitted StandardScaler. '
        f'Predictions never retrain the network.</p>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            f'<div class="prob-card mint">'
            f'<div class="prob-label">Test Accuracy</div>'
            f'<div class="prob-value" style="font-size:1.75rem;margin-top:0.35rem;">{tm["test_acc"]:.2%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="prob-card lavender">'
            f'<div class="prob-label">Test F1-Score</div>'
            f'<div class="prob-value" style="font-size:1.75rem;margin-top:0.35rem;">{tm["f1"]:.2%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="prob-card gray">'
            f'<div class="prob-label">Unique Samples</div>'
            f'<div class="prob-value" style="font-size:1.75rem;margin-top:0.35rem;">1,348</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="info-card">'
        f'<div class="panel-title">Architecture &amp; Parameters</div>'
        f'<div class="meta-row"><span class="meta-k">Dataset</span><span class="meta-v">{html.escape(meta["dataset"])}</span></div>'
        f'<div class="meta-row"><span class="meta-k">Original / Deduplicated rows</span><span class="meta-v">1,372 &rarr; 1,348 (24 duplicates removed)</span></div>'
        f'<div class="meta-row"><span class="meta-k">Hidden layers</span><span class="meta-v">{html.escape(str(layers))}</span></div>'
        f'<div class="meta-row"><span class="meta-k">Activation function</span><span class="meta-v">{html.escape(activation)}</span></div>'
        f'<div class="meta-row"><span class="meta-k">Precision (Inauthentic)</span><span class="meta-v">{tm["precision"]:.2%}</span></div>'
        f'<div class="meta-row"><span class="meta-k">Recall (Inauthentic)</span><span class="meta-v">{tm["recall"]:.2%}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="feedback-card warning">'
        f'<span class="feedback-icon">{ICON_ALERT}</span>'
        f'<div><strong>Scope note:</strong> This application classifies banknotes from '
        f'four pre-extracted numerical wavelet features. It does not scan or analyze uploaded banknote images.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------- Router ----------
input_page = st.Page(input_view, title="Feature Input", icon=":material/payments:", default=True)
results_page = st.Page(results_view, title="Prediction Results", icon=":material/donut_large:", url_path="results")
history_page = st.Page(history_view, title="Prediction History", icon=":material/history:", url_path="history")
model_page = st.Page(model_view, title="Model Info", icon=":material/tune:", url_path="model")

nav = st.navigation([input_page, results_page, history_page, model_page], position="hidden")
nav.run()
