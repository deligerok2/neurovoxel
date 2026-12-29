"""Display AtlasReader cluster tables and their corresponding images."""

from pathlib import Path

import pandas as pd
import streamlit as st
from pandas import DataFrame


def render_cluster_reports(atlasreader_dir: Path) -> None:
    """Render one expandable report per variable folder."""
    variable_dirs = sorted(
        path for path in atlasreader_dir.iterdir() if path.is_dir()
    )
    if not variable_dirs:
        st.info("No variable folders were found in atlasreader_output.")
        return

    for variable_dir in variable_dirs:
        with st.expander(variable_dir.name):
            cluster_tables = sorted(variable_dir.rglob("*_clusters.csv"))
            if not cluster_tables:
                st.info("No AtlasReader cluster tables were found.")
                continue

            for clusters_path in cluster_tables:
                st.markdown(f"#### {clusters_path.parent.name}")
                try:
                    clusters: DataFrame = pd.read_csv(  # pyright: ignore[reportUnknownMemberType]
                        clusters_path
                    )
                except (OSError, pd.errors.ParserError) as error:
                    st.error(f"Could not read {clusters_path.name}: {error}")
                    continue

                if "cluster_id" not in clusters.columns:
                    st.warning(
                        f"{clusters_path.name} does not contain a "
                        "cluster_id column."
                    )
                    st.dataframe(  # pyright: ignore[reportUnknownMemberType]
                        clusters,
                        hide_index=True,
                    )
                    continue

                st.caption("Select a cluster row to view its image.")
                table_key = "atlasreader-clusters-" + clusters_path.relative_to(
                    atlasreader_dir
                ).with_suffix("").as_posix().replace("/", "--")
                selection = st.dataframe(  # pyright: ignore[reportUnknownMemberType]
                    clusters,
                    hide_index=True,
                    key=table_key,
                    on_select="rerun",
                    selection_mode="single-row",
                )
                selected_rows = selection.selection.rows
                if not selected_rows:
                    continue

                row_index = selected_rows[0]
                try:
                    cluster_id = int(clusters.iloc[row_index]["cluster_id"])
                except (TypeError, ValueError, OverflowError):
                    st.warning("The selected cluster ID is not an integer.")
                    continue

                image_name = (
                    f"{clusters_path.name.removesuffix('_clusters.csv')}"
                    f"_cluster{cluster_id:02d}.png"
                )
                image_path = clusters_path.with_name(image_name)
                if image_path.is_file():
                    st.image(image_path, caption=f"Cluster {cluster_id}")
                else:
                    st.warning(f"No image found for cluster {cluster_id}.")
