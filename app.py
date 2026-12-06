"""Airtel Care and Retention Desk — ChatGPT-inspired Conversational UI (offline, deterministic)."""
from datetime import datetime
import html
import json
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from part_d_model import CONTACT_COST_INR, RETAINED_VALUE_INR, RETENTION_RATE
from part_e_queue import RISK_ORDER, URGENCY_ORDER
from rag import answer_question, build_index, retrieve_top_k

NAV_ITEMS = [
    "AI Care Assistant",
    "Dashboard",
    "Customers",
    "Support Tickets",
    "Churn Prediction",
    "Retention Queue",
    "Knowledge Base",
    "Reports",
]

SUGGESTED_PROMPTS = [
    ("Network", "How can I resolve my network issue?"),
    ("Billing", "Explain my billing problem."),
    ("Cancellation", "What is the cancellation policy?"),
    ("Refund", "How can I get a duplicate-charge refund?"),
]

st.set_page_config(
    page_title="Airtel Care & Retention Desk",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_theme():
    """Apply minimal ChatGPT-inspired UI: dark sidebar, crisp light main area, Airtel red accents."""
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
        }
        .stApp {
            background-color: #FFFFFF;
            color: #111827;
        }
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 6.5rem;
            max-width: 1120px;
        }
        /* Dark left sidebar */
        [data-testid="stSidebar"] {
            background-color: #171717;
            border-right: 1px solid #2A2A2A;
            color: #ECECEC;
        }
        [data-testid="stSidebar"] * {
            color: #ECECEC;
        }
        [data-testid="stSidebar"] .stRadio > label {
            display: none;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            padding: 0.42rem 0.65rem;
            border-radius: 8px;
            margin-bottom: 0.15rem;
            transition: background-color 0.15s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background-color: #262626;
        }
        [data-testid="stSidebar"] div.stButton > button {
            background-color: #262626;
            color: #FFFFFF;
            border: 1px solid #3A3A3A;
            border-radius: 8px;
            width: 100%;
            text-align: left;
            font-weight: 500;
            padding: 0.45rem 0.75rem;
        }
        [data-testid="stSidebar"] div.stButton > button:hover {
            background-color: #E40000;
            border-color: #E40000;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] hr {
            border-color: #2A2A2A;
        }
        .sidebar-logo {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.2rem 0.25rem 0.85rem 0.25rem;
            border-bottom: 1px solid #2A2A2A;
            margin-bottom: 0.85rem;
        }
        .airtel-mark {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: linear-gradient(135deg, #E40000 0%, #B80000 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.05rem;
            flex-shrink: 0;
        }
        .sidebar-section-label {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #9CA3AF !important;
            margin: 0.75rem 0 0.35rem 0.25rem;
        }
        .sidebar-profile {
            margin-top: 1rem;
            padding: 0.65rem 0.7rem;
            background-color: #212121;
            border: 1px solid #2F2F2F;
            border-radius: 10px;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }
        .profile-avatar {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            background-color: #E40000;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.8rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        /* Welcome & ChatGPT-inspired chat stream */
        .chat-shell {
            max-width: 780px;
            margin: 0 auto;
        }
        .welcome-box {
            text-align: center;
            padding: 3.2rem 1rem 1.8rem 1rem;
        }
        .welcome-badge {
            display: inline-block;
            background: #FEF2F2;
            color: #E40000;
            border: 1px solid #FECACA;
            border-radius: 999px;
            padding: 0.25rem 0.8rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.9rem;
        }
        .welcome-title {
            font-size: 2rem;
            font-weight: 700;
            color: #111827;
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }
        .welcome-sub {
            font-size: 1rem;
            color: #6B7280;
            margin: 0;
        }
        .chat-row-user {
            display: flex;
            justify-content: flex-end;
            margin: 0.9rem 0;
        }
        .chat-bubble-user {
            background-color: #F3F4F6;
            color: #111827;
            border: 1px solid #E5E7EB;
            border-radius: 18px 18px 4px 18px;
            padding: 0.75rem 1.05rem;
            max-width: 76%;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .chat-row-ai {
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            margin: 0.9rem 0;
        }
        .ai-avatar {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            background: #E40000;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.82rem;
            font-weight: 700;
            flex-shrink: 0;
            margin-top: 0.15rem;
        }
        .chat-bubble-ai {
            background-color: #FFFFFF;
            color: #111827;
            border: 1px solid #E5E7EB;
            border-radius: 4px 18px 18px 18px;
            padding: 0.85rem 1.1rem;
            max-width: 85%;
            font-size: 0.95rem;
            line-height: 1.55;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        }
        .chat-bubble-ai-fallback {
            background-color: #FFFBEB;
            border-color: #FDE68A;
        }
        .chat-bubble-ai-blocked {
            background-color: #FEF2F2;
            border-color: #FECACA;
        }
        .chat-meta {
            font-size: 0.73rem;
            color: #9CA3AF;
            margin-top: 0.35rem;
        }
        .source-pill-box {
            margin-top: 0.65rem;
            padding: 0.55rem 0.75rem;
            background-color: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-left: 3px solid #E40000;
            border-radius: 8px;
            font-size: 0.83rem;
            color: #374151;
        }
        /* Prompt cards & primary send styling in main pane */
        .main div.stButton > button {
            border-radius: 12px;
            border: 1px solid #E5E7EB;
            background-color: #FAFAFA;
            color: #111827;
            font-weight: 500;
            transition: all 0.15s ease;
        }
        .main div.stButton > button:hover {
            border-color: #E40000;
            background-color: #FEF2F2;
            color: #B80000;
        }
        .main .st-key-ask button {
            background-color: #E40000 !important;
            color: #FFFFFF !important;
            border-color: #E40000 !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            height: 2.65rem;
        }
        .main .st-key-ask button:hover {
            background-color: #B80000 !important;
        }
        .main .st-key-question input {
            border-radius: 999px !important;
            border: 1px solid #D1D5DB !important;
            padding: 0.6rem 1.1rem !important;
            background-color: #FFFFFF !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05) !important;
        }
        .main .st-key-question input:focus {
            border-color: #E40000 !important;
            box-shadow: 0 0 0 2px rgba(228, 0, 0, 0.15) !important;
        }
        /* Fixed bottom composer bar when question input is present */
        [data-testid="stHorizontalBlock"]:has(.st-key-question) {
            position: fixed;
            bottom: 1.1rem;
            left: calc(50% + 7rem);
            transform: translateX(-50%);
            width: min(760px, calc(100vw - 20rem));
            background: rgba(255, 255, 255, 0.96);
            backdrop-filter: blur(8px);
            border: 1px solid #E5E7EB;
            border-radius: 28px;
            padding: 0.45rem 0.65rem;
            box-shadow: 0 8px 28px rgba(17, 24, 39, 0.09);
            z-index: 99;
        }
        @media (max-width: 900px) {
            [data-testid="stHorizontalBlock"]:has(.st-key-question) {
                left: 50%;
                width: calc(100vw - 2rem);
            }
        }
        /* Minimal cards for secondary operational tabs */
        .page-header {
            border-bottom: 1px solid #E5E7EB;
            padding-bottom: 0.75rem;
            margin-bottom: 1.1rem;
        }
        .page-header h1 {
            margin: 0;
            font-size: 1.5rem;
            font-weight: 700;
            color: #111827;
        }
        .page-header p {
            margin: 0.2rem 0 0 0;
            color: #6B7280;
            font-size: 0.9rem;
        }
        .kpi-card {
            background-color: #FAFAFA;
            border: 1px solid #E5E7EB;
            border-top: 3px solid #E40000;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.6rem;
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #6B7280;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #111827;
            margin: 0.15rem 0;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #6B7280;
        }
        .kb-card {
            background-color: #FAFAFA;
            border: 1px solid #E5E7EB;
            border-left: 3px solid #E40000;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _page_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, sub: str):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_rag_store():
    """Load selected RAG configuration and precompute chunk embeddings once."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        cfg = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv", dtype=str, keep_default_na=False)
    chunks, embs = build_index(kb_df, cfg["strategy"])
    article_titles = dict(zip(kb_df["article_id"], kb_df["title"]))
    return {
        "chunks": chunks,
        "embs": embs,
        "k": int(cfg["k"]),
        "threshold": float(cfg["threshold"]),
        "strategy": str(cfg["strategy"]),
        "article_titles": article_titles,
        "kb_df": kb_df,
    }


@st.cache_data
def load_core_data():
    """Load subscribers, tickets, and churn summary from SQLite and Part D outputs."""
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    try:
        subscribers = pd.read_sql_query(
            """
            SELECT s.*, p.plan_name, p.line, p.monthly_price_inr, p.data_cap_gb
            FROM subscribers s
            INNER JOIN plans p ON p.plan_id = s.plan_id
            ORDER BY s.subscriber_id ASC
            """,
            con,
        )
        tickets = pd.read_sql_query(
            """
            SELECT t.*, a.agent_name
            FROM tickets t
            INNER JOIN agents a ON a.agent_id = t.agent_id
            ORDER BY t.created_at DESC, t.ticket_id DESC
            """,
            con,
        )
    finally:
        con.close()

    tickets["status"] = tickets["resolution_hours"].apply(
        lambda v: "Resolved" if pd.notna(v) else "Open"
    )
    churn_scores = pd.read_csv("outputs/churn_scores.csv")
    subscribers = subscribers.merge(churn_scores, on="subscriber_id", how="left")
    with open("outputs/churn_scores_summary.json", encoding="utf-8") as f:
        churn_summary = json.load(f)
    return subscribers, tickets, churn_scores, churn_summary


@st.cache_data
def load_usage_data():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    try:
        return pd.read_sql_query(
            "SELECT subscriber_id, month, data_gb FROM monthly_usage ORDER BY subscriber_id, month",
            con,
        )
    finally:
        con.close()


@st.cache_data
def load_churn_artifacts():
    with open("outputs/chosen_threshold.json", encoding="utf-8") as f:
        chosen_threshold = json.load(f)
    return {
        "chosen_threshold": chosen_threshold,
        "model_comp": pd.read_csv("outputs/model_comparison.csv"),
        "lr_coefs": pd.read_csv("outputs/lr_coefficients.csv"),
        "threshold_table": pd.read_csv("outputs/threshold_table.csv"),
        "imbalance_comp": pd.read_csv("outputs/imbalance_comparison.csv"),
        "leakage_scan": pd.read_csv("outputs/leakage_scan.csv"),
    }


@st.cache_data
def load_queue_artifacts():
    with open("outputs/queue_evaluation.json", encoding="utf-8") as f:
        queue_eval = json.load(f)
    return {
        "queue_eval": queue_eval,
        "priority_queue": pd.read_csv("outputs/priority_queue.csv"),
        "extraction_results": pd.read_csv("outputs/extraction_results.csv"),
    }


@st.cache_data
def load_report_artifacts():
    return {
        "clean_tickets": pd.read_csv("data/clean/tickets.csv"),
        "features": pd.read_csv("outputs/subscriber_features.csv"),
        "descriptives": pd.read_csv("outputs/descriptives.csv"),
        "hyp_tests": pd.read_csv("outputs/hypothesis_tests.csv"),
        "conf_intervals": pd.read_csv("outputs/confidence_intervals.csv"),
        "outliers": pd.read_csv("outputs/outliers.csv"),
        "plan_summary": pd.read_csv("outputs/sql_q02_plan_summary.csv"),
    }


def _archive_current_chat():
    """Save non-empty active conversation into recent_chats."""
    hist = st.session_state.get("history", [])
    if not hist:
        return
    title = hist[0]["question"][:38] + ("..." if len(hist[0]["question"]) > 38 else "")
    chat_id = st.session_state.get("active_chat_id")
    existing = next((c for c in st.session_state.recent_chats if c["id"] == chat_id), None)
    if existing:
        existing["messages"] = list(hist)
        existing["title"] = title
    else:
        new_id = len(st.session_state.recent_chats) + 1
        st.session_state.recent_chats.insert(
            0,
            {"id": new_id, "title": title, "messages": list(hist)},
        )
        st.session_state.active_chat_id = new_id


def _start_new_chat():
    _archive_current_chat()
    st.session_state.history = []
    st.session_state.active_chat_id = None
    st.session_state.nav = "AI Care Assistant"


def _load_chat(chat_id: int):
    chat = next((c for c in st.session_state.recent_chats if c["id"] == chat_id), None)
    if chat is not None:
        st.session_state.history = list(chat["messages"])
        st.session_state.active_chat_id = chat["id"]
        st.session_state.nav = "AI Care Assistant"


def _clear_chat():
    st.session_state.history = []
    st.session_state.active_chat_id = None


def _submit_question(question: str, store: dict) -> tuple[str, str]:
    """Run guardrails + grounded RAG pipeline for a question and append to history."""
    with st.spinner("Searching Airtel Knowledge Base..."):
        decision = guard(question)
        if decision != "allow":
            status_kind = "warning"
            outcome = f"Blocked: {decision}"
            sources = []
            top_sim = 0.0
        else:
            top_sim, top_chunks = retrieve_top_k(
                question, store["chunks"], store["embs"], store["k"]
            )
            outcome = answer_question(
                question,
                store["chunks"],
                store["embs"],
                store["k"],
                store["threshold"],
            )
            if outcome in (FALLBACK, REFUSAL):
                status_kind = "error"
                sources = []
            else:
                status_kind = "success"
                sources = top_chunks

    st.session_state.history.append({
        "question": question,
        "outcome": outcome,
        "status_kind": status_kind,
        "timestamp": datetime.now().strftime("%H:%M"),
        "top_sim": round(float(top_sim), 4),
        "sources": [
            {
                "article_id": c["article_id"],
                "title": store["article_titles"].get(c["article_id"], ""),
                "text": c["text"],
            }
            for c in sources
        ],
    })
    _archive_current_chat()
    return status_kind, outcome


def _render_ai_chat(store: dict):
    """Render minimal ChatGPT-inspired AI Care Assistant view."""
    st.markdown('<div class="chat-shell">', unsafe_allow_html=True)

    latest_status = None
    if not st.session_state.history:
        st.markdown(
            """
            <div class="welcome-box">
                <span class="welcome-badge">Airtel Care Assistant · Offline Grounded RAG</span>
                <h1 class="welcome-title">How can I help you today?</h1>
                <p class="welcome-sub">Ask anything about Airtel customer support.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p_cols = st.columns(2)
        for idx, (tag, prompt_text) in enumerate(SUGGESTED_PROMPTS):
            with p_cols[idx % 2]:
                if st.button(f"{tag} · {prompt_text}", key=f"suggested_{idx}", use_container_width=True):
                    latest_status = _submit_question(prompt_text, store)
                    st.rerun()
    else:
        hdr_l, hdr_r = st.columns([5, 1])
        hdr_l.caption(
            f"Grounded policy search (`{store['strategy']}`, `k={store['k']}`, threshold `{store['threshold']:.2f}`)"
        )
        if hdr_r.button("Clear chat", key="clear_chat", use_container_width=True, on_click=_clear_chat):
            pass

    # Fixed bottom composer (keeps key="question" and key="ask" for AppTest compatibility)
    show_timestamps = st.checkbox("Show timestamps", value=True, key="show_ts")
    multiline = st.checkbox("Multiline input", value=False, key="multiline_mode")

    if multiline:
        multi_q = st.text_area(
            "Multiline message",
            key="question_multi",
            placeholder="Paste a multi-line customer ticket or detailed policy question...",
            height=90,
            label_visibility="collapsed",
        )
        if st.button("Send multiline ↑", key="ask_multi"):
            latest_status = _submit_question(multi_q, store)

    c_in, c_btn = st.columns([11, 1.5])
    with c_in:
        question = st.text_input(
            "Ask the care desk",
            key="question",
            placeholder="Ask anything about Airtel customer support...",
            label_visibility="collapsed",
        )
    with c_btn:
        clicked = st.button("↑", key="ask", use_container_width=True, help="Send message")

    if clicked:
        latest_status = _submit_question(question, store)

    # Render conversation turns (user right, AI left)
    for item in st.session_state.history:
        q_html = html.escape(item["question"]).replace("\n", "<br>")
        ts_html = f'<div class="chat-meta">{item.get("timestamp", "")}</div>' if show_timestamps and item.get("timestamp") else ""
        st.markdown(
            f"""
            <div class="chat-row-user">
                <div class="chat-bubble-user">{q_html}{ts_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        kind = item.get("status_kind", "success")
        bubble_cls = "chat-bubble-ai"
        if kind == "error":
            bubble_cls += " chat-bubble-ai-fallback"
        elif kind == "warning":
            bubble_cls += " chat-bubble-ai-blocked"

        ans_html = html.escape(item["outcome"]).replace("\n", "<br>")
        extra_html = ""
        if item.get("sources"):
            src_lines = "".join(
                f"<div><strong>{html.escape(s['article_id'])} — {html.escape(s['title'])}:</strong> "
                f"{html.escape(s['text'])}</div>"
                for s in item["sources"]
            )
            extra_html = (
                f'<div class="source-pill-box">'
                f'<strong>Knowledge Base Sources</strong> (top cosine similarity: {item.get("top_sim", 0):.4f})'
                f"{src_lines}</div>"
            )
        elif item["outcome"] == FALLBACK:
            extra_html = (
                f'<div class="source-pill-box">'
                f'I could not match this closely enough to an official article '
                f'(top similarity {item.get("top_sim", 0):.4f} &lt; threshold {store["threshold"]:.2f}). '
                f'Try asking about plan changes, data rollover, router replacement, duplicate charge refunds, '
                f'international roaming, SIM replacement, or early closure fees.'
                f"</div>"
            )

        st.markdown(
            f"""
            <div class="chat-row-ai">
                <div class="ai-avatar">A</div>
                <div class="{bubble_cls}">{ans_html}{extra_html}{ts_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Emit Streamlit status element once for the latest turn (preserves AppTest contract)
    if latest_status is not None:
        kind, outcome = latest_status
        if kind == "warning":
            st.warning(outcome)
        elif kind == "error":
            st.error(outcome)
        else:
            st.success(outcome)

    st.markdown("</div>", unsafe_allow_html=True)


def _render_dashboard(subs: pd.DataFrame, tix: pd.DataFrame, summary: dict):
    _page_header(
        "Operations Dashboard",
        "Real-time snapshot of subscribers, support tickets, resolution SLA, and churn predictions.",
    )
    total_customers = len(subs)
    total_tickets = len(tix)
    high_risk = int(summary["rows_per_band"]["High"])
    resolved_tickets = int((tix["status"] == "Resolved").sum())
    open_tickets = total_tickets - resolved_tickets

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Total Customers", f"{total_customers:,}", f"Actual churned: {int(subs['churned'].sum()):,} ({subs['churned'].mean()*100:.2f}%)")
    with c2:
        _kpi_card("Support Tickets", f"{total_tickets:,}", f"90-day window (avg {tix['resolution_hours'].mean():.1f}h)")
    with c3:
        _kpi_card("High Churn Risk", f"{high_risk:,}", f"Threshold >= {summary['threshold']:.2f} ({summary['churn_rate_per_band']['High']*100:.1f}% churn rate)")
    with c4:
        _kpi_card("Resolved Tickets", f"{resolved_tickets:,}", f"Open: {open_tickets:,} ({resolved_tickets/total_tickets*100:.1f}% closed)")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Churn Risk Distribution")
        band_order = ["High", "Medium", "Low"]
        band_counts = [summary["rows_per_band"][b] for b in band_order]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        bars = ax.bar(band_order, band_counts, color=["#E40000", "#F59E0B", "#10B981"])
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Subscribers")
        ax.set_title(f"Risk Bands across {total_customers:,} Subscribers (OOF AUC {summary['oof_roc_auc']:.3f})")
        for bar, cnt in zip(bars, band_counts):
            ax.text(bar.get_x() + bar.get_width() / 2, cnt + 25, f"{cnt:,}", ha="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Ticket Status & Category Mix")
        cat_status = pd.crosstab(tix["category"], tix["status"]).reindex(
            columns=["Resolved", "Open"], fill_value=0
        )
        fig2, ax2 = plt.subplots(figsize=(6, 3.6))
        cat_status.plot(kind="bar", stacked=True, ax=ax2, color=["#1F2937", "#E40000"])
        ax2.set_ylim(bottom=0)
        ax2.set_xlabel("Category")
        ax2.set_ylabel("Tickets")
        ax2.set_title(f"{resolved_tickets:,} Resolved vs {open_tickets:,} Open Tickets by Category")
        plt.xticks(rotation=25, ha="right")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    tbl_left, tbl_right = st.columns(2)
    with tbl_left:
        st.subheader("Recent Support Tickets")
        recent_cols = ["ticket_id", "subscriber_id", "created_at", "category", "priority", "status", "city"]
        st.dataframe(tix[recent_cols].head(10), use_container_width=True, hide_index=True)

    with tbl_right:
        st.subheader("High-Risk Customer Overview")
        high_df = (
            subs.loc[subs["risk_band"] == "High"]
            .sort_values("churn_probability", ascending=False)
            [["subscriber_id", "name", "plan_name", "monthly_charges_inr", "tenure_months", "churn_probability"]]
            .head(10)
        )
        st.dataframe(high_df, use_container_width=True, hide_index=True)


def _render_customers(subs: pd.DataFrame):
    _page_header("Customer Directory", "Search subscribers, inspect plan pricing, tenure, usage history, and predicted churn risk.")
    usage = load_usage_data()

    f1, f2, f3, f4 = st.columns(4)
    query = f1.text_input("Search ID, Name, or Phone", key="cust_search")
    city_sel = f2.selectbox("City", ["All"] + sorted(subs["city"].unique().tolist()), key="cust_city")
    plan_sel = f3.selectbox("Plan", ["All"] + sorted(subs["plan_name"].unique().tolist()), key="cust_plan")
    band_sel = f4.selectbox("Churn Risk Band", ["All", "High", "Medium", "Low"], key="cust_band")

    df = subs.copy()
    if query.strip():
        q = query.strip().lower()
        df = df.loc[
            df["subscriber_id"].str.lower().str.contains(q, na=False)
            | df["name"].str.lower().str.contains(q, na=False)
            | df["phone"].str.contains(q, na=False)
        ]
    if city_sel != "All":
        df = df.loc[df["city"] == city_sel]
    if plan_sel != "All":
        df = df.loc[df["plan_name"] == plan_sel]
    if band_sel != "All":
        df = df.loc[df["risk_band"] == band_sel]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Customers", f"{len(df):,}")
    m2.metric("Avg Monthly Charge", f"INR {df['monthly_charges_inr'].mean():.0f}" if len(df) else "N/A")
    m3.metric("Avg Tenure", f"{df['tenure_months'].mean():.1f} mo" if len(df) else "N/A")
    m4.metric("High-Risk Share", f"{(df['risk_band'] == 'High').mean()*100:.1f}%" if len(df) else "0.0%")

    show_cols = [
        "subscriber_id", "name", "phone", "city", "plan_name", "line",
        "contract", "monthly_charges_inr", "tenure_months", "churn_probability", "risk_band",
    ]
    st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    if len(df):
        selected_id = st.selectbox("Inspect Customer Details", df["subscriber_id"].head(100).tolist(), key="cust_detail_id")
        rec = df.loc[df["subscriber_id"] == selected_id].iloc[0]
        d1, d2 = st.columns(2)
        with d1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <strong>{rec['subscriber_id']} — {rec['name']}</strong><br>
                    Plan: {rec['plan_name']} ({rec['line']}, {rec['contract']})<br>
                    Charges: INR {rec['monthly_charges_inr']:.0f}/mo | Tenure: {int(rec['tenure_months'])} months<br>
                    Autopay: {'Yes' if rec['autopay'] == 1 else 'No'} | Risk: <strong>{rec['risk_band']}</strong> ({rec['churn_probability']:.4f})
                </div>
                """,
                unsafe_allow_html=True,
            )
        with d2:
            sub_u = usage.loc[usage["subscriber_id"] == selected_id]
            if len(sub_u):
                st.line_chart(sub_u.set_index("month")["data_gb"], height=170)


def _render_tickets(tix: pd.DataFrame):
    _page_header("Support Tickets", "Filter, search, and inspect customer complaints, priorities, and resolution status.")

    f1, f2, f3, f4, f5 = st.columns(5)
    q_txt = f1.text_input("Search Ticket / Subscriber / Text", key="tix_search")
    cat_sel = f2.selectbox("Category", ["All"] + sorted(tix["category"].unique().tolist()), key="tix_cat")
    prio_sel = f3.selectbox("Priority", ["All", "High", "Medium", "Low"], key="tix_prio")
    stat_sel = f4.selectbox("Status", ["All", "Resolved", "Open"], key="tix_status")
    chan_sel = f5.selectbox("Channel", ["All"] + sorted(tix["channel"].unique().tolist()), key="tix_chan")

    df = tix.copy()
    if q_txt.strip():
        q = q_txt.strip().lower()
        df = df.loc[
            df["ticket_id"].str.lower().str.contains(q, na=False)
            | df["subscriber_id"].str.lower().str.contains(q, na=False)
            | df["text"].str.lower().str.contains(q, na=False)
        ]
    if cat_sel != "All":
        df = df.loc[df["category"] == cat_sel]
    if prio_sel != "All":
        df = df.loc[df["priority"] == prio_sel]
    if stat_sel != "All":
        df = df.loc[df["status"] == stat_sel]
    if chan_sel != "All":
        df = df.loc[df["channel"] == chan_sel]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered Tickets", f"{len(df):,}")
    m2.metric("Resolved", f"{int((df['status'] == 'Resolved').sum()):,}")
    m3.metric("Open", f"{int((df['status'] == 'Open').sum()):,}")
    m4.metric("Avg Resolution Hours", f"{df['resolution_hours'].mean():.2f}h" if df["resolution_hours"].notna().any() else "N/A")

    cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "status", "city", "agent_name", "resolution_hours", "text"]
    st.dataframe(df[cols], use_container_width=True, hide_index=True)


def _render_churn_prediction(subs: pd.DataFrame, summary: dict):
    _page_header("Churn Prediction & Economics", "Logistic Regression model (OOF AUC 0.8727), leakage controls, standardised drivers, and INR cost threshold.")
    art = load_churn_artifacts()
    chosen = art["chosen_threshold"]
    coefs = art["lr_coefs"]
    tt = art["threshold_table"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Selected Model", "Logistic Regression", "5-fold CV AUC 0.8783 | F1 0.5447")
    with c2:
        _kpi_card("OOF ROC-AUC", f"{summary['oof_roc_auc']:.4f}", f"All {len(subs):,} subscribers scored out-of-fold")
    with c3:
        _kpi_card("Chosen Threshold", f"{chosen['threshold']:.2f}", f"F1-optimal: {chosen['f1_optimal_threshold']:.2f} (INR {chosen['net_value_at_f1_optimal_inr']:,.0f})")
    with c4:
        _kpi_card("Test Net Value", f"INR {chosen['net_value_inr']:,.0f}", f"Call INR {CONTACT_COST_INR} | Save {int(RETENTION_RATE*100)}% x INR {RETAINED_VALUE_INR:,}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Standardised Prediction Factors")
        sorted_c = coefs.sort_values("coefficient")
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        colors = ["#10B981" if v < 0 else "#E40000" for v in sorted_c["coefficient"]]
        ax.barh(sorted_c["feature"], sorted_c["coefficient"], color=colors)
        ax.axvline(0, color="#374151", linewidth=0.9)
        ax.set_xlabel("Standardised LR Coefficient")
        ax.set_title("Churn Risk Drivers (+) vs Protective Factors (-)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Net Retention Value by Threshold (INR)")
        fig2, ax2 = plt.subplots(figsize=(6.2, 4.2))
        ax2.plot(tt["threshold"], tt["net_value_inr"], marker="o", color="#E40000", linewidth=2)
        ax2.axvline(chosen["threshold"], color="#1F2937", linestyle="--", label=f"Chosen T={chosen['threshold']:.2f}")
        ax2.set_xlabel("Probability Threshold")
        ax2.set_ylabel("Net Value (INR)")
        ax2.set_title(f"Peak Net Value INR {chosen['net_value_inr']:,.0f} at T={chosen['threshold']:.2f}")
        ax2.legend()
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Subscriber Risk Lookup")
    band_filter = st.multiselect("Filter Risk Bands", ["High", "Medium", "Low"], default=["High", "Medium"], key="churn_bands")
    view_df = subs.loc[subs["risk_band"].isin(band_filter)].sort_values("churn_probability", ascending=False)
    st.dataframe(
        view_df[["subscriber_id", "name", "plan_name", "contract", "monthly_charges_inr", "tenure_months", "churn_probability", "risk_band", "churned"]],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Model Benchmark, Imbalance Comparison & Leakage Scan"):
        st.markdown("**16-Model 5-Fold Cross-Validation**")
        st.dataframe(art["model_comp"], use_container_width=True, hide_index=True)
        st.markdown("**Imbalance Handling Comparison**")
        st.dataframe(art["imbalance_comp"], use_container_width=True, hide_index=True)
        st.markdown("**Leakage Scan (Excluded >= 0.90 AUC)**")
        st.dataframe(art["leakage_scan"], use_container_width=True, hide_index=True)


def _render_retention_queue(subs: pd.DataFrame, tix: pd.DataFrame, scores: pd.DataFrame):
    _page_header("Retention Priority Queue", "Urgency + Churn Risk prioritization over accepted LLM ticket extractions.")
    qart = load_queue_artifacts()
    qe = qart["queue_eval"]
    pq = qart["priority_queue"]
    ext = qart["extraction_results"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Base Churn Rate", f"{qe['base_churn_rate']*100:.2f}%", "Across all 2,388 subscribers")
    with c2:
        _kpi_card("Risk-Aware Churn Rate", f"{qe['risk_aware_churn_rate']*100:.2f}%", f"{qe['risk_aware_distinct_subscribers']} distinct subscribers in top 25")
    with c3:
        _kpi_card("Risk-Aware Lift", f"{qe['risk_aware_lift']:.2f}x", f"vs Urgency-Only {qe['urgency_only_churn_rate']*100:.1f}%")
    with c4:
        _kpi_card("Low-Band Displaced", f"{qe['urgency_only_low_band_tickets']}", "Urgent Low-risk tickets moved below High-risk")

    enriched_pq = (
        pq.merge(subs[["subscriber_id", "name", "city", "plan_name", "monthly_charges_inr"]], on="subscriber_id", how="left")
        .merge(tix[["ticket_id", "created_at", "text"]], on="ticket_id", how="left")
    )
    st.subheader("Top-25 Risk-Aware Retention Queue")
    st.dataframe(
        enriched_pq[["ticket_id", "subscriber_id", "name", "city", "plan_name", "urgency", "issue_type", "risk_band", "churn_probability", "text"]],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Compare Risk-Aware vs Urgency-Only Ordering (All 293 Accepted Extractions)"):
        acc = ext.loc[ext["status"] == "accepted"].merge(
            tix[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id", how="left"
        ).merge(scores, on="subscriber_id", how="left")
        acc["urgency_rank"] = acc["urgency"].map(URGENCY_ORDER)
        acc["risk_rank"] = acc["risk_band"].map(RISK_ORDER)
        u_only = acc.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(25)
        st.markdown("**Urgency-Only Top 25**")
        st.dataframe(
            u_only[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability", "created_at"]],
            use_container_width=True,
            hide_index=True,
        )


def _render_knowledge_base(store: dict):
    _page_header("Support Knowledge Base", "Browse and search the 16 official Airtel help-centre policy articles.")
    kb_df = store["kb_df"]

    col1, col2 = st.columns([2, 1])
    search_q = col1.text_input("Search Knowledge Base (keywords or question)", key="kb_search")
    mode = col2.selectbox("Search Mode", ["Similarity Ranking (hash_embed)", "Keyword Filter"], key="kb_mode")

    if search_q.strip():
        if mode.startswith("Similarity"):
            _, ranked = retrieve_top_k(search_q, store["chunks"], store["embs"], len(store["chunks"]))
            ordered_ids = [c["article_id"] for c in ranked]
            display_df = kb_df.set_index("article_id").loc[ordered_ids].reset_index()
        else:
            q = search_q.strip().lower()
            display_df = kb_df.loc[
                kb_df["article_id"].str.lower().str.contains(q)
                | kb_df["title"].str.lower().str.contains(q)
                | kb_df["text"].str.lower().str.contains(q)
            ]
    else:
        display_df = kb_df

    st.caption(f"Showing {len(display_df)} of {len(kb_df)} articles")
    for _, row in display_df.iterrows():
        st.markdown(
            f"""
            <div class="kb-card">
                <strong>{row['article_id']} — {row['title']}</strong><br>
                <span>{row['text']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_reports():
    from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

    _page_header("Statistical & Analytics Reports", "Part C statistical evidence, SQL plan summaries, and Part A data quality audit.")
    rep = load_report_artifacts()
    raw_tix = rep["clean_tickets"]
    features = rep["features"]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Metro City Resolution Time")
        fig1 = chart_city_bar(raw_tix)
        st.pyplot(fig1)
        plt.close(fig1)
    with c2:
        st.subheader("Resolution Time Distribution")
        fig2 = chart_resolution_hist(raw_tix)
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Feature Correlation Matrix")
    fig3 = chart_corr_heatmap(features)
    st.pyplot(fig3)
    plt.close(fig3)

    t1, t2 = st.columns(2)
    with t1:
        st.subheader("Hypothesis Tests (T1–T5)")
        st.dataframe(rep["hyp_tests"], use_container_width=True, hide_index=True)
        st.subheader("95% Confidence Intervals (Metro Cities)")
        st.dataframe(rep["conf_intervals"], use_container_width=True, hide_index=True)
    with t2:
        st.subheader("Plan Summary (SQL q02)")
        st.dataframe(rep["plan_summary"], use_container_width=True, hide_index=True)
        st.subheader("Ticket Descriptives & Outliers")
        st.dataframe(rep["descriptives"], use_container_width=True, hide_index=True)
        st.dataframe(rep["outliers"], use_container_width=True, hide_index=True)


def main():
    """Render the ChatGPT-inspired Airtel Care & Retention Desk application."""
    _inject_theme()
    store = load_rag_store()

    if "history" not in st.session_state:
        st.session_state.history = []
    if "recent_chats" not in st.session_state:
        st.session_state.recent_chats = []
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = None

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-logo">
                <div class="airtel-mark">A</div>
                <div>
                    <div style="font-weight:700;font-size:0.98rem;color:#FFFFFF;">Airtel Care</div>
                    <div style="font-size:0.74rem;color:#9CA3AF;">Retention &amp; AI Desk</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button("+ New Chat", key="new_chat", use_container_width=True, on_click=_start_new_chat)

        st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
        section = st.radio("Navigation", NAV_ITEMS, key="nav")

        st.markdown('<div class="sidebar-section-label">Recent Chats</div>', unsafe_allow_html=True)
        if st.session_state.recent_chats:
            for chat in st.session_state.recent_chats[:6]:
                st.button(
                    f"💬 {chat['title']}",
                    key=f"load_chat_{chat['id']}",
                    use_container_width=True,
                    on_click=_load_chat,
                    args=(chat["id"],),
                )
        else:
            st.caption("No saved chats yet.")

        for item in st.session_state.history[-4:]:
            st.sidebar.markdown(f"**Q:** {item['question']}")
            st.sidebar.divider()

        st.markdown(
            """
            <div class="sidebar-profile">
                <div class="profile-avatar">CX</div>
                <div>
                    <div style="font-weight:600;font-size:0.84rem;color:#FFFFFF;">Care Desk Analyst</div>
                    <div style="font-size:0.72rem;color:#9CA3AF;">Offline Grounded Mode</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if section == "AI Care Assistant":
        _render_ai_chat(store)
    else:
        subs, tix, scores, summary = load_core_data()
        if section == "Dashboard":
            _render_dashboard(subs, tix, summary)
        elif section == "Customers":
            _render_customers(subs)
        elif section == "Support Tickets":
            _render_tickets(tix)
        elif section == "Churn Prediction":
            _render_churn_prediction(subs, summary)
        elif section == "Retention Queue":
            _render_retention_queue(subs, tix, scores)
        elif section == "Knowledge Base":
            _render_knowledge_base(store)
        elif section == "Reports":
            _render_reports()


if __name__ == "__main__":
    main()
