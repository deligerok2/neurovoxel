"""Input controls for the AtlasReader cluster visualization app."""

from pathlib import Path

import streamlit as st


def render_input() -> Path | None:
    """Return the AtlasReader output directory selected by the user."""
    st.subheader(
        "Input for AtlasReader Cluster Results", text_alignment="center"
    )

    transferred_dir = st.session_state.pop("cluster_transfer_dir", None)
    default_path = st.session_state.get("cluster_results_path", "")
    if transferred_dir is not None:
        st.session_state["cluster_results_path"] = str(transferred_dir)

    with st.container(horizontal=True, horizontal_alignment="center"):
        results_path = st.text_input(
            "NeuroVoxel output folder or its atlasreader_output folder",
            value=default_path if transferred_dir is None else None,
            key="cluster_results_path",
            width=1500,
        )

    if not results_path:
        st.error("Enter a path to the results directory.")
        return None

    results_dir = Path(results_path).expanduser()
    atlasreader_dir = (
        results_dir
        if results_dir.name == "atlasreader_output"
        else results_dir / "atlasreader_output"
    )

    try:
        if atlasreader_dir.is_dir():
            return atlasreader_dir
    except OSError:
        pass

    st.error(f"No atlasreader_output folder found at: {results_dir}")
    return None
