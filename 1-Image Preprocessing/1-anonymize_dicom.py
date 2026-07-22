import argparse
import os
from pathlib import Path

import pydicom


def anonymize_dicom_files(dicom_folder: str, output_folder: str) -> None:
    input_path = Path(dicom_folder).resolve()
    output_path = Path(output_folder).resolve()

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_path}")

    if input_path == output_path:
        raise ValueError("Input folder and output folder must be different.")

    for root, _, files in os.walk(input_path):
        root_path = Path(root)
        relative_path = root_path.relative_to(input_path)
        target_directory = output_path / relative_path
        target_directory.mkdir(parents=True, exist_ok=True)

        for filename in files:
            if not filename.lower().endswith(".dcm"):
                continue

            source_file = root_path / filename
            target_file = target_directory / filename

            dataset = pydicom.dcmread(source_file)

            dataset.PatientName = "ANONYMOUS"
            dataset.PatientID = "ANONYMOUS"

            fields_to_clear = [
                "PatientAddress",
                "PatientTelephoneNumbers",
                "PatientSex",
                "PatientAge",
                "PatientBirthDate",
                "OtherPatientIDs",
            ]

            for field in fields_to_clear:
                if field in dataset:
                    dataset.data_element(field).value = ""

            dataset.save_as(target_file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_folder")
    parser.add_argument("output_folder")
    args = parser.parse_args()

    anonymize_dicom_files(args.input_folder, args.output_folder)


if __name__ == "__main__":
    main()