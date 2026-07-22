import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def z_score_normalization(
    image_data: np.ndarray,
    mask_zero: bool = False,
    epsilon: float = 1e-7,
) -> np.ndarray:
    if mask_zero:
        mask = image_data != 0

        if not np.any(mask):
            return image_data.astype(np.float32)

        normalized_data = np.zeros_like(image_data, dtype=np.float32)
        values = image_data[mask]
        mean = np.mean(values)
        standard_deviation = np.std(values)

        normalized_data[mask] = (
            values - mean
        ) / (standard_deviation + epsilon)

        return normalized_data

    mean = np.mean(image_data)
    standard_deviation = np.std(image_data)

    return (
        (image_data - mean) / (standard_deviation + epsilon)
    ).astype(np.float32)


def normalize_nifti_files(
    input_folder: str,
    output_folder: str,
    mask_zero: bool = False,
) -> None:
    input_path = Path(input_folder).resolve()
    output_path = Path(output_folder).resolve()

    if not input_path.is_dir():
        raise FileNotFoundError(
            f"Input folder does not exist: {input_path}"
        )

    if input_path == output_path:
        raise ValueError(
            "Input folder and output folder must be different."
        )

    output_path.mkdir(parents=True, exist_ok=True)

    nifti_files = [
        file
        for file in input_path.rglob("*")
        if file.is_file()
        and (
            file.name.lower().endswith(".nii")
            or file.name.lower().endswith(".nii.gz")
        )
    ]

    for input_file in nifti_files:
        relative_path = input_file.relative_to(input_path)
        output_file = output_path / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            image = nib.load(str(input_file))
            image_data = image.get_fdata(dtype=np.float32)

            normalized_data = z_score_normalization(
                image_data=image_data,
                mask_zero=mask_zero,
            )

            normalized_image = nib.Nifti1Image(
                normalized_data,
                image.affine,
                image.header.copy(),
            )

            normalized_image.set_data_dtype(np.float32)
            nib.save(normalized_image, str(output_file))

            print(f"Processed: {input_file}")

        except Exception as error:
            print(f"Failed: {input_file}: {error}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_folder")
    parser.add_argument("output_folder")
    parser.add_argument(
        "--mask-zero",
        action="store_true",
    )
    args = parser.parse_args()

    normalize_nifti_files(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        mask_zero=args.mask_zero,
    )


if __name__ == "__main__":
    main()