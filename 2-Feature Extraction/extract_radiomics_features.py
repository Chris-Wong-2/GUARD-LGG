import argparse
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from radiomics import featureextractor


def get_file_id(file_path: Path) -> str:
    name = file_path.name

    if name.lower().endswith(".nii.gz"):
        return name[:-7]

    return file_path.stem


def prepare_mask(mask_path: Path, temporary_directory: Path) -> Path | None:
    mask_image = nib.load(str(mask_path))
    mask_data = mask_image.get_fdata()

    if not np.any(mask_data != 0):
        return None

    if np.all(np.isin(np.unique(mask_data), [0, 1])):
        return mask_path

    binary_mask = (mask_data != 0).astype(np.uint8)
    temporary_mask_path = temporary_directory / mask_path.name

    updated_mask = nib.Nifti1Image(
        binary_mask,
        mask_image.affine,
        mask_image.header.copy(),
    )
    updated_mask.set_data_dtype(np.uint8)
    nib.save(updated_mask, str(temporary_mask_path))

    return temporary_mask_path


def extract_radiomics_features(
    image_folder: str,
    mask_folder: str,
    parameter_file: str,
    output_file: str,
    error_log: str,
    label: int = 1,
    include_diagnostics: bool = False,
) -> None:
    image_path = Path(image_folder).resolve()
    mask_path = Path(mask_folder).resolve()
    parameter_path = Path(parameter_file).resolve()
    output_path = Path(output_file).resolve()
    error_log_path = Path(error_log).resolve()

    if not image_path.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {image_path}")

    if not mask_path.is_dir():
        raise FileNotFoundError(f"Mask folder does not exist: {mask_path}")

    if not parameter_path.is_file():
        raise FileNotFoundError(f"Parameter file does not exist: {parameter_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_log_path.parent.mkdir(parents=True, exist_ok=True)

    extractor = featureextractor.RadiomicsFeatureExtractor(str(parameter_path))
    feature_records = []
    error_records = []

    image_files = sorted(
        file
        for file in image_path.iterdir()
        if file.is_file()
        and (
            file.name.lower().endswith(".nii")
            or file.name.lower().endswith(".nii.gz")
        )
    )

    with tempfile.TemporaryDirectory() as temporary_folder:
        temporary_directory = Path(temporary_folder)

        for image_file in image_files:
            mask_file = mask_path / image_file.name
            file_id = get_file_id(image_file)

            if not mask_file.is_file():
                error_records.append(
                    f"{image_file.name}\tMask file does not exist"
                )
                print(f"Failed: {image_file.name}: mask file does not exist")
                continue

            try:
                prepared_mask = prepare_mask(mask_file, temporary_directory)

                if prepared_mask is None:
                    error_records.append(
                        f"{image_file.name}\tMask does not contain an ROI"
                    )
                    print(f"Failed: {image_file.name}: mask does not contain an ROI")
                    continue

                extracted_features = extractor.execute(
                    str(image_file),
                    str(prepared_mask),
                    label=label,
                )

                if not include_diagnostics:
                    extracted_features = {
                        key: value
                        for key, value in extracted_features.items()
                        if not key.startswith("diagnostics_")
                    }

                feature_records.append(
                    {
                        "ID": file_id,
                        **extracted_features,
                    }
                )

                print(f"Processed: {image_file.name}")

            except Exception as error:
                error_records.append(
                    f"{image_file.name}\t{type(error).__name__}: {error}"
                )
                print(f"Failed: {image_file.name}: {error}")

    feature_dataframe = pd.DataFrame(feature_records)
    feature_dataframe.to_excel(output_path, index=False)

    if error_records:
        error_log_path.write_text(
            "\n".join(error_records) + "\n",
            encoding="utf-8",
        )
    elif error_log_path.exists():
        error_log_path.unlink()

    print(f"Feature file: {output_path}")
    print(f"Successful files: {len(feature_records)}")
    print(f"Failed files: {len(error_records)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image_folder")
    parser.add_argument("mask_folder")
    parser.add_argument("parameter_file")
    parser.add_argument("output_file")
    parser.add_argument(
        "--error-log",
        default="radiomics_errors.txt",
    )
    parser.add_argument(
        "--label",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
    )
    args = parser.parse_args()

    extract_radiomics_features(
        image_folder=args.image_folder,
        mask_folder=args.mask_folder,
        parameter_file=args.parameter_file,
        output_file=args.output_file,
        error_log=args.error_log,
        label=args.label,
        include_diagnostics=args.include_diagnostics,
    )


if __name__ == "__main__":
    main()