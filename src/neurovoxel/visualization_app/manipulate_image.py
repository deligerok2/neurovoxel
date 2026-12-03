"""Manipulate the input images for the NeuroVoxel visualization app."""

import nibabel as nib
from matplotlib.figure import Figure
from nanslice import Layer  # pyright: ignore[reportMissingTypeStubs]
from nanslice.jupyter import (  # pyright: ignore[reportMissingTypeStubs]
    slices,  # pyright: ignore[reportUnknownVariableType]
)
from nibabel.nifti1 import Nifti1Image
from nilearn.image import (  # pyright: ignore[reportMissingTypeStubs]
    math_img,  # pyright: ignore[reportUnknownVariableType, reportMissingTypeStubs]
)


def manipulate_image(
    image: Nifti1Image,
    background_image: Nifti1Image | None = None,
    title: str = "Neuroimage",
    color_map: str = "gray",
    rm_zero_voxels: bool = True,
) -> Figure:
    """Render a NIfTI image as an anatomical grayscale slice figure."""
    layers = []

    if background_image is not None:
        layers.append( # pyright: ignore[reportUnknownMemberType]
            Layer(background_image, cmap="gray", label="Background")
        )

    if rm_zero_voxels:
        alpha_image = math_img( # pyright: ignore[reportUnknownVariableType]
            "np.where(img == 0, 0.0, 1.0)",
            img=image,
        )

        foreground = Layer(
            image,
            cmap=color_map,
            label=title,
            alpha=alpha_image,
            alpha_lim=(0, 1),
        )
    else:
        foreground = Layer(image, cmap=color_map, label=title)

    layers.append(foreground) # pyright: ignore[reportUnknownMemberType]

    return slices(
        layers,
        nrows=5,
        ncols=5,
        cbar=1,
        title=title,
    )
