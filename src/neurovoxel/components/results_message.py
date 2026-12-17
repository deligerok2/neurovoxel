"""Display message that results are ready and available for visualization."""

from html import escape

import streamlit as st


def render_results_message() -> None:
    """Render message that results are ready."""
    with st.container(horizontal_alignment="center", gap="xxsmall"):
        st.header(
            "Analysis Results Available",
            anchor="analysis-results-available",
            text_alignment="center",
        )
        st.caption(
            "Download results and/or transfer results to visualization app",
            text_alignment="center",
        )


def render_results_jump(
    *, target_key: str = "results-actions", label: str = "Results"
) -> None:
    """Render a floating link that scrolls to a keyed results container."""
    target = escape(target_key)
    st.html(
        f"""
        <a id="results-jump" href="#{target}" data-target-key="{target}" hidden
        style="position: fixed; bottom: 1.5rem; right: 1.5rem;
                z-index: 1000; padding: 0.6rem 1rem; border-radius: 2rem;
                background: #1f2937; color: white; text-decoration: none;">
        ↓ {escape(label)}
        </a>
        """
        """
        <script>
        (() => {
            const link = document.getElementById("results-jump");
            if (!link) return;

            const [actions] = document.getElementsByClassName(
                `st-key-${link.dataset.targetKey}`
            );
            if (!actions) return;

            link.addEventListener("click", (event) => {
                event.preventDefault();
                actions.scrollIntoView({ block: "center" });
            });

            const observer = new IntersectionObserver(([entry]) => {
                link.hidden = entry.isIntersecting ||
                              entry.boundingClientRect.top < 0;
            });

            observer.observe(actions);
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )
