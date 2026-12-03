"""Tests for the visualization app's image input controls."""

from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest

import neurovoxel.visualization_app.input as mod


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
    streamlit_mock.empty.return_value.text_input.return_value = ""
    monkeypatch.setattr(mod, "st", streamlit_mock)
    return streamlit_mock


def test_render_input_lists_and_saves_selected_nifti_files(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """Show individual choices and persist checked image paths."""
    first_image = tmp_path / "first.nii"
    second_image = tmp_path / "second.nii.gz"
    (tmp_path / "notes.txt").touch()
    first_image.touch()
    second_image.touch()
    fake_st.empty.return_value.text_input.return_value = str(tmp_path)
    fake_st.checkbox.side_effect = lambda label, **kwargs: label == "first.nii"

    assert mod.render_input() is True

    assert fake_st.checkbox.call_args_list[0].args[0] == "first.nii"
    assert fake_st.checkbox.call_args_list[1].args[0] == "second.nii.gz"
    assert fake_st.session_state.results["selected_images"] == [
        str(first_image.resolve())
    ]
    assert fake_st.checkbox.call_count == 2


def test_render_input_reports_directory_without_nifti_images(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """A valid directory with no NIfTI files has no selectable images."""
    (tmp_path / "notes.txt").touch()
    fake_st.empty.return_value.text_input.return_value = str(tmp_path)
    fake_st.session_state.results["selected_images"] = ["old-image.nii"]

    assert mod.render_input() is True

    fake_st.info.assert_called_once_with(
        "No NIfTI images (.nii or .nii.gz) found in this directory."
    )
    assert fake_st.session_state.results["selected_images"] == []
    fake_st.checkbox.assert_not_called()


def test_render_input_rejects_missing_directory(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """A nonexistent directory is rejected and clears stale selections."""
    missing_directory = tmp_path / "missing"
    fake_st.empty.return_value.text_input.return_value = str(missing_directory)
    fake_st.session_state.results["selected_images"] = ["old-image.nii"]

    assert mod.render_input() is False

    fake_st.error.assert_called_once_with(
        f"Directory does not exist: {missing_directory}"
    )
    assert fake_st.session_state.results["selected_images"] == []


def test_render_background_input_saves_valid_image_path(
    fake_st: MagicMock,
    tmp_path: Path,
) -> None:
    """Keep the valid background path where the visualization page reads it."""
    background_image = tmp_path / "background.nii.gz"
    background_image.touch()
    fake_st.empty.return_value.text_input.return_value = str(background_image)

    assert mod.render_background_input(
        "Background image path",
    ) is True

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