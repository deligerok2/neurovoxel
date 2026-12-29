"""NeuroVoxel user application."""

# pyright: reportMissingTypeStubs=false

import argparse
import os
import shutil
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO
from zipfile import ZipFile

import numpy as np
import psutil
import streamlit as st

from neurovoxel.components.data import render_entity_table
from neurovoxel.components.footer import render_footer
from neurovoxel.components.header import render_header
from neurovoxel.components.model_runner import (
    render_model_runner,
)
from neurovoxel.components.results_message import (
    render_results_jump,
    render_results_message,
)
from neurovoxel.components.user_input import (
    render_analysis_param_input,
    render_bids_input,
    render_inference_choices,
    render_outputdir_input,
    render_table_input,
    render_template_input,
)
from neurovoxel.utils.formula import SubjectTermError, validate_query_subject
from neurovoxel.utils.load_parse import (
    load_bids,
    load_config,
    parse_layout,
    parse_query,
)
from neurovoxel.utils.model_diagnostics import (
    generate_ols_results_pdf,
    save_ols_diagnostic_maps,
)
from neurovoxel.utils.output import (
    parameter_output,
    save_parameters,
)
from neurovoxel.utils.viz import save_all_maps

if TYPE_CHECKING:
    from neurovoxel.utils.model_diagnostics import StatValues


def _bids_source() -> tuple[str, str | None]:
    paths = st.session_state.get("paths", {})
    return paths["bids_root"], paths.get("bids_cache") or None


def _load_dataset() -> None:
    """Load the configured BIDS dataset into session state."""
    bids_root, bids_cache = _bids_source()
    info_loading_bids_box = st.empty()
    info_loading_bids_box.info("Loading BIDS dataset...")
    layout = load_bids(
        bids_root=Path(bids_root),
        cache_path=Path(bids_cache) if bids_cache else None,
    )
    entity_df = parse_layout(layout)
    st.session_state.layout = layout
    st.session_state.entity_df = entity_df
    st.session_state.loaded_bids_source = (bids_root, bids_cache)
    info_loading_bids_box.empty()
    st.toast("BIDS dataset loaded successfully!")


def _handle_query() -> tuple[str | None, object | None]:
    query = st.text_input(
        "Enter query",
        value=st.session_state.get("analysis", {}).get("query"),
        key="query_input",
    )
    if not query:
        return None, None

    st.session_state.analysis["query"] = query
    try:
        if "entity_df" in st.session_state and "source_tbl" in st.session_state:
            lhs, rhs = parse_query(
                query,
                st.session_state.entity_df["name"].tolist(),
                st.session_state.source_tbl,
            )
            render_inference_choices(rhs)
            return lhs, rhs
        validate_query_subject(query)
    except SubjectTermError as error:
        st.error(str(error))

    return None, None


def _cleanup_temp_directory(
    temp_directory: TemporaryDirectory[str],
) -> None:
    """Remove a session's temporary files when its cache is released."""
    temp_directory.cleanup()


@st.cache_resource(
    scope="session",
    on_release=_cleanup_temp_directory,
)
def _get_session_temp_directory() -> TemporaryDirectory[str]:
    """Keep one temporary root alive across reruns in this session."""
    return TemporaryDirectory(prefix="neurovoxel-")


def _save_ols_diagnostics(outpath: Path) -> None:
    """Write the OLS report when finite diagnostics are available."""
    stat_values: dict[str, StatValues] = {}
    for key in ("r_square", "f_stat", "f_pvalues"):
        values = np.asarray(st.session_state.result[key], dtype=np.float64)
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            continue

        stat_values[key] = {
            "array": values,
            "vmax": max(float(finite_values.max()), 1.0)
            if key == "f_stat"
            else 1.0,
        }

    if stat_values:
        md_path = outpath / "Model Diagnostics"
        md_path.mkdir(parents=True, exist_ok=True)
        generate_ols_results_pdf(
            stat_values=stat_values,
            masker=st.session_state.masker,
            bg_img=st.session_state.get("paths", {}).get("template"),
            output_path=md_path / "model_diagnostic_summary.pdf",
        )
        save_ols_diagnostic_maps(
            stat_values=stat_values,
            masker=st.session_state.masker,
            output_dir=md_path,
        )


def _save_atlasreader_reports(
    outpath: Path, statistical_maps: dict[str, list[str]]
) -> list[str]:
    """Generate a separate AtlasReader report for each exported t map."""
    from atlasreader import (  # noqa: PLC0415
        create_output,  # pyright: ignore[reportUnknownVariableType]
    )

    with st.spinner("Running atlasreader..."):
        atlasreader_path = outpath / "atlasreader_output"
        t_map_suffix = "_stat-t_map.nii.gz"
        report_files: list[str] = []
        for map_name in chain.from_iterable(statistical_maps.values()):
            if not map_name.endswith(t_map_suffix):
                continue

            report_path = atlasreader_path / map_name.removesuffix(t_map_suffix)
            report_path.mkdir(parents=True, exist_ok=True)
            create_output(
                outpath / "Main_OLS_Results" / map_name,
                cluster_extent=st.session_state.analysis.get(
                    "cluster_extent", 0
                ),
                outdir=report_path,
            )
            report_files.extend(
                file_path.relative_to(atlasreader_path).as_posix()
                for file_path in sorted(report_path.iterdir())
                if file_path.is_file()
            )

    return report_files


def _save_analysis_results(
    lhs: str,
    valid_outputdir: bool,
    no_download_button: bool = False,
    federated_analysis: bool = False,
) -> None:
    """Run the analysis and optionally save or package its outputs."""
    render_model_runner(lhs)

    if no_download_button and not valid_outputdir:
        return

    if no_download_button:
        outpath = Path(st.session_state.get("paths", {}).get("outputdir"))
    else:
        outpath = Path(_get_session_temp_directory().name) / "analysis-results"
        shutil.rmtree(outpath, ignore_errors=True)
        outpath.mkdir()

    analysis = st.session_state.analysis.copy()
    analysis.pop("inference_terms", None)
    nifti_output = outpath / "Main_OLS_Results"
    statistical_maps = save_all_maps(
        nifti_output,
        st.session_state.result,
        st.session_state.masker,
        lhs,
    )

    atlasreader_output = (
        _save_atlasreader_reports(outpath, statistical_maps)
        if analysis.get("atlasreader", False)
        else None
    )

    paths = st.session_state.paths.copy()
    if not no_download_button:
        paths.pop("outputdir", None)
    output_parameters = parameter_output(
        paths,
        analysis,
        statistical_maps,
        "tbl.csv",
        atlasreader_output,
        federated_analysis=federated_analysis,
    )

    save_parameters(outpath / "parameters.json", output_parameters)

    if not federated_analysis:
        st.session_state.results_tbl.to_csv(outpath / "tbl.csv", index=False)

    _save_ols_diagnostics(outpath)

    st.session_state.analysis_results_dir = outpath.resolve()
    st.session_state.pop("result", None)
    st.session_state.pop("masker", None)

    if no_download_button:
        st.session_state.saved_results_dir = outpath.resolve()
    else:
        archive_path = (
            Path(_get_session_temp_directory().name) / "neurovoxel_results.zip"
        )
        with ZipFile(archive_path, mode="w") as archive:
            for file_path in outpath.rglob("*"):
                if file_path.is_file():
                    archive.write(
                        file_path, arcname=file_path.relative_to(outpath)
                    )
        st.session_state.download_archive_path = archive_path


def _render_analysis_results(no_download_button: bool = False) -> None:
    """Render completed results from session state on every app rerun."""
    summary_stats = st.session_state.results_tbl.describe()
    with st.container(horizontal_alignment="center"):
        st.subheader("Data summary", text_alignment="center")
        st.dataframe(summary_stats, width="content")  # pyright: ignore[reportUnknownMemberType]
    render_results_message()

    download_archive_path = (
        None
        if no_download_button
        else st.session_state.get("download_archive_path")
    )
    if download_archive_path is not None:
        download_archive_path = Path(download_archive_path)
    saved_results_dir = (
        st.session_state.get("saved_results_dir")
        if no_download_button
        else None
    )
    if download_archive_path is None and saved_results_dir is None:
        return

    with st.container(
        key="results-actions", horizontal=True, horizontal_alignment="center"
    ):
        if download_archive_path is not None:

            def open_download_archive() -> BinaryIO:
                return download_archive_path.open("rb")

            st.download_button(
                label="Download results",
                data=open_download_archive,
                file_name="neurovoxel_results.zip",
                mime="application/zip",
                on_click="ignore",
            )
        if st.button("Visualize Main Results"):
            results_dir = st.session_state.get(
                "analysis_results_dir", saved_results_dir
            )
            if results_dir is not None:
                st.session_state.visualization_transfer_dir = results_dir
                st.switch_page("pages/visualization_page.py")

        if st.session_state.get("analysis", {}).get(
            "atlasreader", False
        ) and st.button("Visualize Cluster Results"):
            results_dir = st.session_state.get(
                "analysis_results_dir", saved_results_dir
            )
            if results_dir is not None:
                st.session_state.cluster_transfer_dir = results_dir
                st.switch_page("pages/cluster_visualization.py")

    render_results_jump()


def main(
    config_file: Path | None = None,
    autoload: bool = False,
    debug: bool = False,
    no_download_button: bool = False,
    federated_analysis: bool = False,
) -> None:
    """Main entry point for the NeuroVoxel Streamlit app.

    This function is callable directly. When run as a script,
    the argparse-based CLI in the ``__main__`` block parses
    command-line flags and calls this function.
    """
    st.set_page_config(page_title="NeuroVoxel", layout="wide")
    render_header()
    st.session_state.setdefault("paths", {})
    st.session_state.setdefault("analysis", {})
    st.session_state.setdefault("results", {})
    st.session_state.setdefault("visualization_results", False)

    if config_file:
        st.info(f"Using NeuroVoxel configuration file: {config_file}")
        if not st.session_state.get("startup_config_loaded", False):
            config = load_config(Path(config_file))
            st.session_state.paths.update(config.get("paths", {}))
            st.session_state.analysis.update(config.get("analysis", {}))
            st.session_state.startup_config_loaded = True
            st.toast(
                "Configuration file loaded and validated! "
                "Inputs will be pre-filled."
            )

    with st.container():
        # left/right UI setup
        col1, col2 = st.columns(2)
        with col1:
            valid_bids = render_bids_input(autoload)

            load_btn = (
                _bids_source() != st.session_state.get("loaded_bids_source")
                if autoload and valid_bids
                else st.button("Load BIDS dataset", disabled=not valid_bids)
            )

            if load_btn:
                _load_dataset()

            render_table_input(autoload)
            valid_outputdir = (
                render_outputdir_input(
                    autoload,
                    no_download_button=no_download_button,
                )
                if no_download_button
                else False
            )
        with col2:
            render_template_input("Brain template image", "template", autoload)
            valid_mask = render_template_input(
                "Binary brain mask specifying voxels to analyze",
                "mask",
                autoload,
            )
            with st.expander("Advanced"):
                render_analysis_param_input(autoload)

    if "entity_df" in st.session_state:
        # Render editable table; save any user edits to session state
        st.session_state.entity_df = render_entity_table(
            st.session_state.entity_df
        )

    lhs, rhs = _handle_query()

    run_btn = st.button(
        "Run analysis",
        disabled=not (
            lhs and valid_mask and (not no_download_button or valid_outputdir)
        ),
    )
    if run_btn and lhs and rhs is not None:
        _save_analysis_results(
            lhs,
            valid_outputdir=valid_outputdir,
            no_download_button=no_download_button,
            federated_analysis=federated_analysis,
        )
        st.session_state.analysis_complete = True

    if st.session_state.get("analysis_complete") is True:
        _render_analysis_results(no_download_button=no_download_button)

    render_footer()
    if debug:
        with st.container():
            _render_ram_usage()
        with st.expander("Session State"):
            st.write(st.session_state)

    switch_page = st.button("Go to Visualization Page")
    if switch_page:
        st.switch_page("pages/visualization_page.py")


def get_ram_usage_mb() -> float:
    """Get the current process's RAM usage in megabytes."""
    process = psutil.Process(os.getpid())
    # Returns Resident Set Size (actual physical RAM used by the app) in MB
    return process.memory_info().rss / (1024**2)


@st.fragment(run_every="1s")
def _render_ram_usage() -> None:
    """Display RAM usage and refresh it every second."""
    st.metric("RAM usage", f"{get_ram_usage_mb():.1f} MB")


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments using argparse.

    Mirrors the previous click options:
      --config-file <path>
      --autoload (flag)
      --debug (flag)
    """
    parser = argparse.ArgumentParser(prog="neurovoxel")
    parser.add_argument(
        "--config-file",
        type=Path,
        help="NeuroVoxel configuration file.",
    )
    parser.add_argument(
        "--autoload",
        action="store_true",
        help="Autoload paths",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )
    parser.add_argument(
        "--no-download-button",
        action="store_true",
        help="Disable download button and automatically save to user-specified output directory",  # noqa: E501
    )
    parser.add_argument(
        "--federated-analysis",
        action="store_true",
        help="Enable federated analysis",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        config_file=args.config_file,
        autoload=args.autoload,
        debug=args.debug,
        no_download_button=args.no_download_button,
        federated_analysis=args.federated_analysis,
    )
