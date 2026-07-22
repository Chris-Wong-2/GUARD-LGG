import argparse
from pathlib import Path

import SimpleITK as sitk


def resample_volume(
    volume: sitk.Image,
    output_spacing: tuple[float, float, float],
    interpolator: int = sitk.sitkLinear,
) -> sitk.Image:
    input_size = volume.GetSize()
    input_spacing = volume.GetSpacing()

    output_size = [
        max(
            1,
            int(round(input_size[index] * input_spacing[index] / output_spacing[index])),
        )
        for index in range(volume.GetDimension())
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetTransform(sitk.Transform(volume.GetDimension(), sitk.sitkIdentity))
    resampler.SetInterpolator(interpolator)
    resampler.SetOutputOrigin(volume.GetOrigin())
    resampler.SetOutputSpacing(output_spacing)
    resampler.SetOutputDirection(volume.GetDirection())
    resampler.SetSize(output_size)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(volume.GetPixelID())

    return resampler.Execute(volume)


def resample_files(
    input_folder: str,
    output_folder: str,
    output_spacing: tuple[float, float, float],
    target_depth: int = 2,
) -> None:
    input_path = Path(input_folder).resolve()
    output_path = Path(output_folder).resolve()

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_path}")

    if input_path == output_path:
        raise ValueError("Input folder and output folder must be different.")

    output_path.mkdir(parents=True, exist_ok=True)

    for current_folder in input_path.rglob("*"):
        if not current_folder.is_dir():
            continue

        relative_folder = current_folder.relative_to(input_path)

        if len(relative_folder.parts) != target_depth:
            continue

        target_folder = output_path / relative_folder
        target_folder.mkdir(parents=True, exist_ok=True)

        for input_file in current_folder.iterdir():
            if not input_file.is_file():
                continue

            output_file = target_folder / input_file.name

            try:
                volume = sitk.ReadImage(str(input_file))
                resampled_volume = resample_volume(volume, output_spacing)
                sitk.WriteImage(resampled_volume, str(output_file))
                print(f"Processed: {input_file}")
            except RuntimeError as error:
                print(f"Failed: {input_file}: {error}")


def parse_spacing(values: list[float]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError("Spacing must contain exactly three values.")

    spacing = tuple(float(value) for value in values)

    if any(value <= 0 for value in spacing):
        raise ValueError("Spacing values must be greater than zero.")

    return spacing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_folder")
    parser.add_argument("output_folder")
    parser.add_argument(
        "--spacing",
        nargs=3,
        type=float,
        default=[1.0, 1.0, 1.0],
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
    )
    args = parser.parse_args()

    output_spacing = parse_spacing(args.spacing)

    resample_files(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        output_spacing=output_spacing,
        target_depth=args.depth,
    )


if __name__ == "__main__":
    main()