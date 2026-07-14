"""
Streamlit chat UI for the Earnings Intelligence Copilot.

Run locally:
    streamlit run app.py

Requires DATABASE_URL and GROQ_API_KEY set (in .env locally, or as HF
Spaces secrets when deployed). Chat history is persisted to the same
Postgres database the agents use (see src/chat_history.py).
"""
import json

import streamlit as st

from src.chat_history import (
    add_message,
    create_conversation,
    get_messages,
    list_conversations,
    update_conversation_title,
)
from src.graph import run_query
from src.ui_theme import inject_custom_css, get_provenance_status

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "JPM", "V"]

st.set_page_config(page_title="Earnings Intelligence Copilot", layout="wide", page_icon="📊")
inject_custom_css()


def classify_error(exc: Exception) -> str:
    """
    Turns a raw exception (most commonly a Groq rate-limit error bubbling
    up from generate() -> agents -> run_query()) into a clear, specific
    message for the UI, instead of a stack trace or a generic failure.

    Distinguishes TPM (per-minute, request-too-large -- waiting doesn't
    help, the request itself needs to be smaller) from TPD (daily quota,
    rolling 24h window -- waiting genuinely does help) since these need
    different guidance, a distinction learned the hard way during this
    project's own eval work.
    """
    msg = str(exc).lower()

    if "tokens per day" in msg or "tpd" in msg:
        return (
            "⏳ Out of free-tier tokens for today (Groq's daily limit). "
            "This resets on a rolling 24-hour basis, not at midnight — "
            "try again in 15–30 minutes."
        )
    if "tokens per minute" in msg or "tpm" in msg or "request too large" in msg:
        return (
            "⚠️ That question needed more data than fits in one request. "
            "Try narrowing it (e.g. specify a fiscal year or quarter, or "
            "ask about financials and risks separately) and try again."
        )
    if "429" in msg or "rate_limit" in msg:
        return "⏳ Hit a rate limit. Please wait a minute and try again."
    if "413" in msg:
        return "⚠️ That request was too large. Try a narrower question."

    return "❌ Something went wrong processing this question. Please try again."


def citation_to_dict(citation) -> dict:
    """Handles both Pydantic v1 (.dict()) and v2 (.model_dump()) without
    needing to know which version is installed."""
    if hasattr(citation, "model_dump"):
        return citation.model_dump()
    if hasattr(citation, "dict"):
        return citation.dict()
    return dict(citation)


def render_message_details(metadata: dict):
    """Expandable panel showing the audit trail behind an assistant
    answer -- SQL used, filing sources, or the raw error if this turn
    failed. This is the transparency piece: nothing here is invented,
    it's literally what the agents used to produce the answer above."""
    if not metadata:
        return

    if metadata.get("error"):
        with st.expander("⚠️ Error details"):
            st.code(metadata.get("raw_error", "no details available"), language=None)
        return

    financial_citations = metadata.get("financial_citations", [])
    filing_citations = metadata.get("filing_citations", [])

    if not financial_citations and not filing_citations and not metadata.get("contradiction_detected"):
        return

    with st.expander("Show sources & details"):
        if metadata.get("contradiction_detected"):
            st.warning(
                f"⚠ Cross-check flagged a possible inconsistency: "
                f"{metadata.get('contradiction_note', 'no detail available')}"
            )

        if financial_citations:
            st.markdown("**Financial data used:**")
            for fc in financial_citations:
                if fc.get("sql_query"):
                    st.code(fc["sql_query"], language="sql")
                    if fc.get("raw_rows"):
                        st.caption(f"{len(fc['raw_rows'])} row(s) returned")
                else:
                    st.caption("No financial data query was needed/available for this question.")

        if filing_citations:
            st.markdown("**Filing sources:**")
            for src in filing_citations:
                st.markdown(
                    f"- {src.get('ticker', '')} {src.get('form_type', '')} "
                    f"(filed {src.get('filing_date', '')}) — [source]({src.get('source_url', '#')})"
                )


def render_assistant_message(content: str, metadata: dict):
    """Renders an assistant answer with its provenance bar (the signature
    UI element -- see ui_theme.py) followed by the answer text and the
    expandable sources/details panel."""
    label, css_class = get_provenance_status(metadata, content)
    st.markdown(
        f'<div class="provenance-bar {css_class}">'
        f'<span class="provenance-label">{label}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(content)
    render_message_details(metadata)


def main():
    st.title("📊 Earnings Intelligence Copilot")
    st.caption(
        "Ask about SEC filings and financial data for 7 large-cap tickers. "
        "Numbers always come from validated structured data, never generated by the LLM."
    )

    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
        st.session_state.messages = []

    with st.sidebar:
        st.markdown("### Conversations")

        if st.button("➕ New conversation", use_container_width=True):
            st.session_state.conversation_id = None
            st.session_state.messages = []
            st.rerun()

        st.divider()

        try:
            conversations = list_conversations()
        except Exception as e:
            st.error(f"Couldn't load conversation history: {e}")
            conversations = []

        for conv in conversations:
            label = conv["title"] or "(untitled)"
            if len(label) > 40:
                label = label[:40] + "…"
            is_active = conv["id"] == st.session_state.conversation_id
            if st.button(
                ("🟢 " if is_active else "") + label,
                key=f"conv_{conv['id']}",
                use_container_width=True,
            ):
                st.session_state.conversation_id = conv["id"]
                st.session_state.messages = get_messages(conv["id"])
                st.rerun()

        st.divider()
        ticker = st.selectbox(
            "Ticker (optional — leave unset for general questions)",
            options=["(none)"] + TICKERS,
            index=0,
        )
        ticker = None if ticker == "(none)" else ticker

    # Render existing conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_assistant_message(msg["content"], msg.get("metadata") or {})
            else:
                st.markdown(msg["content"])

    if not st.session_state.messages and st.session_state.conversation_id is None:
        st.markdown(
            '<div class="provenance-bar status-positive">'
            '<span class="provenance-label">start here</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Ask about revenue, risks, or a combined overview for any of the 7 covered tickers below.")

    question = st.chat_input("Ask about revenue, risks, or a combined overview...")

    if question:
        # Lazily create the conversation on first message, titled from
        # the question itself rather than requiring the user to name it.
        if st.session_state.conversation_id is None:
            title = question[:60] + ("…" if len(question) > 60 else "")
            st.session_state.conversation_id = create_conversation(title=title)

        conv_id = st.session_state.conversation_id

        user_msg = {"role": "user", "content": question, "ticker": ticker, "metadata": None}
        st.session_state.messages.append(user_msg)
        add_message(conv_id, "user", question, ticker=ticker)

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = run_query(question, ticker=ticker)
                    answer_text = result.answer
                    metadata = {
                        "financial_citations": [citation_to_dict(c) for c in result.financial_citations],
                        "filing_citations": [citation_to_dict(c) for c in result.filing_citations],
                        "contradiction_detected": result.contradiction_detected,
                        "contradiction_note": result.contradiction_note,
                    }
                except Exception as e:
                    answer_text = classify_error(e)
                    metadata = {"error": True, "raw_error": str(e)[:2000]}

            render_assistant_message(answer_text, metadata)

        assistant_msg = {"role": "assistant", "content": answer_text, "ticker": ticker, "metadata": metadata}
        st.session_state.messages.append(assistant_msg)
        add_message(conv_id, "assistant", answer_text, ticker=ticker, metadata=metadata)

        st.rerun()


if __name__ == "__main__":
    main()