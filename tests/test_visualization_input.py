"""Tests for the visualization app's image input controls."""

from io import BytesIO
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, Mock
from zipfile import ZipFile

import numpy as np
import pytest
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from nibabel.loadsave import (
    save,  # pyright: ignore[reportUnknownVariableType]
)
from nibabel.nifti1 import Nifti1Image
from PIL import Image
from streamlit.testing.v1 import AppTest

import neurovoxel.visualization_app.input as mod
from neurovoxel.utils import viz


class FakeSessionState(dict[str, object]):
    """Dictionary-backed Streamlit session state."""

    @property
    def paths(self) -> dict[str, str]:
        """Return configured paths."""
        return cast("dict[str, str]", self["paths"])

    @property
    def results(self) -> dict[str, object]:
        """Return visualization results."""
        return cast("dict[str, object]", self["results"])


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Provide a mocked Streamlit interface with isolated state."""
    streamlit_mock = MagicMock()
    streamlit_mock.session_state = FakeSessionState(paths={}, results={})
    streamlit_mock.text_input.return_value = ""
    streamlit_mock.empty.return_value.text_input.return_value = ""
    streamlit_mock.button.return_value = False
    monkeypatch.setattr(mod, "st", streamlit_mock)
    return streamlit_mock


def test_render_input_loads_results_after_click(
    fake_st: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Load and show predictor controls only once the user clicks the button."""
    age_map = tmp_path / "age" / "brain_contrast-age_stat-t_map.nii.gz"
    age_map.parent.mkdir()
    age_map.touch()
    fake_st.text_input.return_value = str(tmp_path)
    viewer = Mock()
    parse = Mock(wraps=mod.parse_input)
    monkeypatch.setattr(mod, "interactive_viz", viewer)
    monkeypatch.setattr(mod, "parse_input", parse)

    assert mod.render_input() is True
    parse.assert_not_called()
    viewer.assert_not_called()
    fake_st.checkbox.assert_not_called()

    fake_st.button.side_effect = [True, False]
    fake_st.checkbox.return_value = True
    assert mod.render_input() is True
    assert fake_st.session_state.results["selected_variables"] == ["age"]
    viewer.assert_called_once_with({"age": {"t": age_map}})
    fake_st.checkbox.assert_called_once_with(
        "age", value=False, key="select_image_age", width=1500
    )

    fake_st.button.side_effect = None
    assert mod.render_input() is True
    parse.assert_called_once_with(tmp_path)
    assert fake_st.session_state.results["selected_variables"] == ["age"]


def test_parse_input_keeps_duplicate_names_in_distinct_subdirectories(
    tmp_path: Path,
) -> None:
    """Keep equal map basenames under their respective predictor keys."""
    age_map = tmp_path / "age" / "map_stat-t.nii.gz"
    sex_map = tmp_path / "sex" / age_map.name
    for path in (age_map, sex_map):
        path.parent.mkdir()
        path.touch()

    assert mod.parse_input(tmp_path) == {
        "age": {"t": age_map},
        "sex": {"t": sex_map},
    }


def test_parse_input_distinguishes_t_and_tfce_maps(tmp_path: Path) -> None:
    """Use the complete statistic suffix and ignore unrelated files."""
    age = tmp_path / "age"
    age.mkdir()
    expected = {
        stat: age / f"brain_contrast-age_stat-{stat}_map.nii.gz"
        for stat in ("t", "tfce", "logpmaxt", "logpmaxtfce")
    }
    for path in expected.values():
        path.touch()
    (age / "notes.txt").touch()
    (age / "other.nii.gz").touch()

    assert mod.parse_input(tmp_path) == {"age": expected}


def test_parse_input_reports_directory_without_predictor_subdirectories(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """Report an empty results layout and return no maps."""
    (tmp_path / "notes.txt").touch()
    assert mod.parse_input(tmp_path) == {}
    fake_st.error.assert_called_once_with(
        "No tested-variable subdirectories found."
    )


def test_render_input_rejects_missing_directory(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """A missing directory disables loading and clears the active results."""
    missing_directory = tmp_path / "missing"
    fake_st.text_input.return_value = str(missing_directory)
    fake_st.session_state.results["active_results_dir"] = tmp_path
    fake_st.session_state.results["visualization_requested"] = True

    assert mod.render_input() is False

    fake_st.error.assert_called_once_with(
        f"The results path is not a directory: {missing_directory}"
    )
    fake_st.button.assert_called_once_with(
        "Visualize results", key="visualize_results_button", disabled=True
    )
    assert "active_results_dir" not in fake_st.session_state.results
    assert fake_st.session_state.results["visualization_requested"] is False
    assert fake_st.session_state.parsed_results == {}


def test_render_background_input_saves_valid_image_path(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """Keep the valid background path where the visualization page reads it."""
    background_image = tmp_path / "background.nii.gz"
    background_image.touch()
    fake_st.empty.return_value.text_input.return_value = str(background_image)

    assert (
        mod.render_background_input(
            "Background image path",
        )
        is True
    )

    assert fake_st.session_state.paths["background"] == str(background_image)
    assert fake_st.session_state.results["background_image"] == str(
        background_image
    )


def test_render_background_input_clears_stale_path_when_missing(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """Do not retain a previous background selection after it is cleared."""
    fake_st.session_state.paths["background"] = str(tmp_path / "old.nii.gz")
    fake_st.session_state.results["background_image"] = "old.nii.gz"
    fake_st.empty.return_value.text_input.return_value = ""

    assert mod.render_background_input("Background image path") is False

    assert "background_image" not in fake_st.session_state.results


def _mock_visualization_renderers(
    monkeypatch: pytest.MonkeyPatch,
    figure_count: int,
) -> Mock:
    """Avoid third-party rendering details while testing the download UI."""

    def make_figure() -> Figure:
        figure = Figure()
        FigureCanvasAgg(figure)
        return figure

    renderer = Mock(side_effect=[make_figure() for _ in range(figure_count)])
    monkeypatch.setattr(viz, "dual_coded_viz", renderer)
    monkeypatch.setattr(mod, "interactive_viz", Mock())
    return renderer


def test_visualization_page_downloads_all_rendered_images(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Offer a ZIP with one PNG per rendered predictor, after plotting."""
    predictors = ("age", "education")
    shape = (10, 10, 10)
    values = np.linspace(0.0, 4.0, num=1000).reshape(shape)
    image = Nifti1Image(values, np.diag([4.0, 4.0, 4.0, 1.0]))
    for predictor in predictors:
        maps = tmp_path / predictor
        maps.mkdir()
        for stat in ("beta", "t", "logpmaxt"):
            save(image, maps / f"map_stat-{stat}_map.nii.gz")

    download = Mock(wraps=st.download_button)
    monkeypatch.setattr(st, "download_button", download)
    renderer = _mock_visualization_renderers(monkeypatch, len(predictors))
    page = (
        Path(__file__).resolve().parents[1]
        / "src/neurovoxel/pages/visualization_page.py"
    )
    app = AppTest.from_file(page, default_timeout=30).run()
    app.text_input(key="results_path").set_value(str(tmp_path)).run()
    app.button(key="visualize_results_button").click().run()

    interactive_background = str(tmp_path / "age/map_stat-beta_map.nii.gz")
    dual_coded_background = str(tmp_path / "education/map_stat-beta_map.nii.gz")
    app.text_input(key="background_input").set_value(interactive_background)
    app.text_input(key="dual_coded_background_input").set_value(
        dual_coded_background
    )
    for predictor in predictors:
        app.checkbox(key=f"select_image_{predictor}").check()
    app.run()

    assert not app.exception
    download.assert_not_called()
    jump_target = 'data-target-key="image-download"'
    assert all(
        jump_target not in element.proto.body for element in app.get("html")
    )
    image_count = len(app.get("image"))

    app.button(key="visualize_images").click().run()

    assert not app.exception
    assert (
        app.session_state["results"]["background_image"]
        == interactive_background
    )
    assert (
        app.session_state["results"]["dual_coded_background_image"]
        == dual_coded_background
    )
    rendered_elements = [element.type for element in app]
    download_index = rendered_elements.index("download_button")
    assert rendered_elements[:download_index].count(
        "image"
    ) == image_count + len(predictors)
    assert download.call_count == 1
    assert renderer.call_count == len(predictors)
    assert download.call_args.args == ("Download images",)
    assert any(jump_target in element.proto.body for element in app.get("html"))
    download_options = download.call_args.kwargs
    assert download_options["file_name"] == "dual_coded_images.zip"
    assert download_options["mime"] == "application/zip"
    assert download_options["on_click"] == "ignore"
    with ZipFile(BytesIO(download_options["data"])) as archive:
        assert set(archive.namelist()) == {
            f"{predictor}_dual_coded.png" for predictor in predictors
        }
        for filename in archive.namelist():
            with Image.open(BytesIO(archive.read(filename))) as png:
                assert png.format == "PNG"
                png.verify()
