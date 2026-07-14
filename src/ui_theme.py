"""
Visual theme for the Streamlit app -- a "ledger/terminal" identity, chosen
because the subject IS financial data provenance: sourced numbers, SQL
audit trails, filing citations. Monospace type is used for anything
numeric or code-like (real financial terminals differentiate data from
prose this way), paired with a clean sans for UI chrome.

The signature element is the colored provenance bar on every assistant
message -- it's a direct visual expression of this project's actual
design principle (never present an answer as more certain than it is),
derived from real message metadata, not decoration.

Note: styling here targets Streamlit's data-testid attributes, which are
the most stable selectors across versions, but Streamlit's internal DOM
can still shift between releases -- if something looks off after a
version bump, that's the first place to check.
"""
import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --paper: #FBFAF6;
    --panel: #F1EFE7;
    --ink: #1B2430;
    --rule: #D8DCE3;
    --signal-positive: #1F7A5C;
    --signal-caution: #B45309;
    --signal-error: #B3261E;
}

/* Force the light theme regardless of system/browser dark-mode
   preference -- without this, inherited text colors meant for a dark
   background can end up invisible against our light panels (this is
   what caused the sidebar ticker label to disappear). */
.stApp {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
}

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    color: var(--ink);
}

code, pre, [data-testid="stCodeBlock"], [data-testid="stCodeBlock"] * {
    font-family: 'IBM Plex Mono', monospace !important;
}

/* App title */
h1 {
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600;
    letter-spacing: -0.01em;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0.6rem;
}

/* Sidebar -- ledger-style list */
[data-testid="stSidebar"] {
    background-color: var(--panel);
    border-right: 1px solid var(--rule);
}
[data-testid="stSidebar"] h3 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--ink);
    opacity: 0.7;
}
[data-testid="stSidebar"] .stButton > button {
    text-align: left;
    justify-content: flex-start;
    background-color: transparent;
    border: none;
    border-bottom: 1px solid var(--rule);
    border-radius: 0;
    padding: 0.5rem 0.25rem;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.85rem;
    color: var(--ink);
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: rgba(31, 122, 92, 0.08);
    color: var(--signal-positive);
}

/* Primary "New conversation" button gets the accent treatment */
[data-testid="stSidebar"] .stButton:first-of-type > button {
    background-color: var(--signal-positive);
    color: var(--paper);
    border-radius: 4px;
    border-bottom: none;
    font-weight: 500;
    padding: 0.5rem 0.75rem;
}
[data-testid="stSidebar"] .stButton:first-of-type > button:hover {
    background-color: #17614A;
    color: var(--paper);
}

/* Provenance bar -- the signature element on assistant messages */
.provenance-bar {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    border-left: 3px solid var(--rule);
    padding: 0.15rem 0 0.15rem 0.6rem;
    margin-bottom: 0.5rem;
}
.provenance-bar.status-positive { border-left-color: var(--signal-positive); }
.provenance-bar.status-caution  { border-left-color: var(--signal-caution); }
.provenance-bar.status-error    { border-left-color: var(--signal-error); }

.provenance-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    opacity: 0.75;
}
.status-positive .provenance-label { color: var(--signal-positive); }
.status-caution  .provenance-label { color: var(--signal-caution); }
.status-error    .provenance-label { color: var(--signal-error); }

/* Chat message spacing/rule */
[data-testid="stChatMessage"] {
    border-bottom: 1px solid var(--rule);
    padding-bottom: 0.75rem;
    margin-bottom: 0.75rem;
}

/* Ticker chip in sidebar select */
[data-testid="stSidebar"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ink) !important;
    opacity: 0.7;
}

/* Expander (sources/details) -- terminal panel feel */
[data-testid="stExpander"] {
    border: 1px solid var(--rule);
    border-radius: 4px;
    background-color: var(--panel);
    box-shadow: 0 1px 2px rgba(27, 36, 48, 0.04);
}

/* Chat input -- override Streamlit's default red focus accent to match
   our palette instead. Also gives it the same paper/rule language as
   everything else, rather than looking like an unstyled default widget. */
[data-testid="stChatInput"] {
    border-radius: 8px;
}
[data-testid="stChatInput"] textarea {
    font-family: 'IBM Plex Sans', sans-serif;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--signal-positive) !important;
    box-shadow: 0 0 0 1px var(--signal-positive) !important;
}

/* Themed spinner -- default Streamlit spinner ignores custom theme
   colors entirely, so it needs a direct override to match the palette. */
[data-testid="stSpinner"] > div > div {
    border-top-color: var(--signal-positive) !important;
}

/* Subtle hover/transition polish -- restrained micro-interaction, not
   decoration for its own sake. Every interactive element should feel
   responsive without calling attention to the fact that it moved. */
[data-testid="stSidebar"] .stButton > button,
[data-testid="stExpander"] summary,
[data-testid="stChatInput"] {
    transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

/* Depth separation for the sidebar -- a faint shadow reads as a distinct
   panel rather than a flat color block sitting next to the main area. */
[data-testid="stSidebar"] {
    box-shadow: 1px 0 3px rgba(27, 36, 48, 0.03);
}
</style>
"""


def inject_custom_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_provenance_status(metadata: dict, content: str) -> tuple[str, str]:
    """
    Determines the (label, css_class) for an assistant message's
    provenance bar, based on real signals already present in the message
    -- not a cosmetic guess:
      - metadata["error"] set        -> ERROR   (a Groq/DB failure occurred)
      - the deterministic "no data" / "cannot answer" decline strings, or
        the "Coverage note" caveat this project appends when data was
        thin -> PARTIAL / DECLINED, both rendered as the caution color
      - otherwise                    -> SOURCED (normal, fully-answered case)
    """
    metadata = metadata or {}
    if metadata.get("error"):
        return "ERROR", "status-error"
    if metadata.get("contradiction_detected"):
        return "INCONSISTENCY FLAGGED", "status-caution"
    content_lower = (content or "").lower()
    if "coverage note" in content_lower:
        return "PARTIAL COVERAGE", "status-caution"
    if (
        "no data" in content_lower
        or "don't have enough information" in content_lower
        or "cannot answer" in content_lower
    ):
        return "DECLINED", "status-caution"

    return "SOURCED", "status-positive"