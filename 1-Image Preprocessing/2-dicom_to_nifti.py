import argparse
import subprocess
import traceback
from pathlib import Path


def convert_dicom_to_nifti(
    input_folder: str,
    output_folder: str,
    tool_path: str,
    log_file: str,
    target_depth: int = 3,
) -> None:
    input_path = Path(input_folder).resolve()
    output_path = Path(output_folder).resolve()
    tool = Path(tool_path).resolve()
    log_path = Path(log_file).resolve()

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_path}")

    if not tool.is_file():
        raise FileNotFoundError(f"dcm2niix executable does not exist: {tool}")

    output_path.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    folders = [
        folder
        for folder in input_path.rglob("*")
        if folder.is_dir()
        and len(folder.relative_to(input_path).parts) == target_depth
    ]

    for current_folder in folders:
        relative_path = current_folder.relative_to(input_path)
        output_directory = output_path / relative_path.parent
        output_directory.mkdir(parents=True, exist_ok=True)

        try:
            subprocess.run(
                [
                    str(tool),
                    "-o",
                    str(output_directory),
                    "-f",
                    "%p",
                    "-z",
                    "y",
                    str(current_folder),
                ],
                check=True,
            )

            for json_file in output_directory.glob("*.json"):
                json_file.unlink()

        except (subprocess.CalledProcessError, OSError) as error:
            error_message = (
                f"Error processing folder: {current_folder}\n"
                f"{error}\n"
                f"{traceback.format_exc()}\n\n"
            )

            with log_path.open("a", encoding="utf-8") as log:
                log.write(error_message)

            print(f"Error processing folder: {current_folder}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_folder")
    parser.add_argument("output_folder")
    parser.add_argument("--tool", required=True)
    parser.add_argument(
        "--log-file",
        default="conversion_errors.txt",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=3,
    )
    args = parser.parse_args()

    convert_dicom_to_nifti(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        tool_path=args.tool,
        log_file=args.log_file,
        target_depth=args.depth,
    )


if __name__ == "__main__":
    main()