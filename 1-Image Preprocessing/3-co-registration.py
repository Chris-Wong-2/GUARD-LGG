#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ANTsPy Co-registration Pipeline
"""

import os
import sys
import time
import glob
import ants
import numpy as np

MRI_ROOT = "/mnt/h/Registration/MRI"

# =========================
# ANTs parameters
# =========================
REGISTRATION_PARAMS = {
    'type_of_transform': 'Rigid',
    'grad_step': 0.1,
    'metric': 'mattes',
    'sampling_strategy': 'regular',
    'sampling_percentage': 0.25,
    'number_of_iterations': [1000, 500, 250, 100],
    'shrink_factors': [8, 4, 2, 1],
    'smoothing_sigmas': [3, 2, 1, 0],
    'verbose': True,
}

# =========================
def register_to_t2(t2_path, moving_path, output_warped):
    print(f"  T2:    {t2_path}")
    print(f"  MOV:   {moving_path}")

    fixed = ants.image_read(t2_path)
    moving = ants.image_read(moving_path)

    # check moving images
    moving_data = moving.numpy()
    fixed_data = fixed.numpy()
    print(f"  FIXED shape: {fixed.shape}, min/max: {fixed_data.min():.2f}/{fixed_data.max():.2f}")
    print(f"  MOVING shape: {moving.shape}, min/max: {moving_data.min():.2f}/{moving_data.max():.2f}")

    if moving_data.max() == 0:
        print("  ❌ ERROR: Moving image is all zeros!")
        return False

    if np.isnan(moving_data).any():
        print("  ❌ ERROR: Moving image contains NaN!")
        return False

    start = time.time()

    moving = ants.iMath(moving, "Normalize")
    fixed = ants.iMath(fixed, "Normalize")

    print("  Running center alignment initialization...")
    try:
        init = ants.affine_initializer(
            fixed=fixed,
            moving=moving,
            search_factor=20,
            radian_fraction=0.1,
            use_principal_axis=False,
            local_search_iterations=10,
            mask=None,
            txfn=None
        )

        moving_init = ants.apply_transforms(
            fixed=fixed,
            moving=moving,
            transformlist=[init],
            interpolator='linear'
        )
        print("  Center alignment done.")
    except Exception as e:
        print(f"  ⚠️ Center alignment failed: {e}, using original moving image")
        moving_init = moving

    print("  Running rigid registration...")
    result = ants.registration(
        fixed=fixed,
        moving=moving_init,
        type_of_transform=REGISTRATION_PARAMS['type_of_transform'],
        grad_step=REGISTRATION_PARAMS['grad_step'],
        metric=REGISTRATION_PARAMS['metric'],
        sampling_strategy=REGISTRATION_PARAMS['sampling_strategy'],
        sampling_percentage=REGISTRATION_PARAMS['sampling_percentage'],
        number_of_iterations=REGISTRATION_PARAMS['number_of_iterations'],
        shrink_factors=REGISTRATION_PARAMS['shrink_factors'],
        smoothing_sigmas=REGISTRATION_PARAMS['smoothing_sigmas'],
        verbose=REGISTRATION_PARAMS['verbose'],
    )

    warped = result['warpedmovout']

    warped_data = warped.numpy()
    if warped_data.max() == 0:
        print("  ❌ ERROR: Output warped image is all zeros!")
        return False

    ants.image_write(warped, output_warped)

    print(f"  DONE: {output_warped} ({time.time() - start:.1f}s)")
    return True
# =========================
def find_files(all_files, patterns):
    matched = []
    for f in all_files:
        for pattern in patterns:
            if f.endswith(pattern) or f == pattern:
                matched.append(f)
                break
    return matched

# =========================
def process_subject(subject_dir):
    print("\n" + "=" * 60)
    print("Subject:", subject_dir)
    print("=" * 60)

    all_files = os.listdir(subject_dir)

    # =========================
    t2_patterns = ["_T2.nii.gz", "T2.nii.gz"]
    t2_files = find_files(all_files, t2_patterns)

    if not t2_files:
        print("❌ No T2 found")
        return False

    t2_path = os.path.join(subject_dir, t2_files[0])
    print("Using T2:", t2_files[0])

    # =========================
    modality_rules = [
        (["_T1.nii.gz", "T1.nii.gz"], "T1_"),
        (["_T1CE.nii.gz", "T1CE.nii.gz"], "T1CE_"),
        (["_CE.nii.gz", "CE.nii.gz"], "CE_"),
        (["_DWI.nii.gz", "DWI.nii.gz"], "DWI_"),
        (["_FLAIR.nii.gz", "FLAIR.nii.gz"], "FLAIR_"),
    ]

    # =========================
    for patterns, prefix in modality_rules:

        moving_files = find_files(all_files, patterns)

        if not moving_files:
            print(f"  - skip {patterns}")
            continue

        for f in moving_files:

            moving_path = os.path.join(subject_dir, f)

            if f.endswith("_T1.nii.gz"):
                output_name = f.replace("_T1.nii.gz", "_T1_CoR.nii.gz")
            elif f == "T1.nii.gz":
                output_name = "T1_CoR.nii.gz"
            elif f.endswith("_T1CE.nii.gz"):
                output_name = f.replace("_T1CE.nii.gz", "_T1CE_CoR.nii.gz")
            elif f == "T1CE.nii.gz":
                output_name = "T1CE_CoR.nii.gz"
            elif f.endswith("_CE.nii.gz"):
                output_name = f.replace("_CE.nii.gz", "_CE_CoR.nii.gz")
            elif f == "CE.nii.gz":
                output_name = "CE_CoR.nii.gz"
            elif f.endswith("_DWI.nii.gz"):
                output_name = f.replace("_DWI.nii.gz", "_DWI_CoR.nii.gz")
            elif f == "DWI.nii.gz":
                output_name = "DWI_CoR.nii.gz"
            elif f.endswith("_FLAIR.nii.gz"):
                output_name = f.replace("_FLAIR.nii.gz", "_FLAIR_CoR.nii.gz")
            elif f == "FLAIR.nii.gz":
                output_name = "FLAIR_CoR.nii.gz"
            else:
                output_name = f.replace(".nii.gz", "_CoR.nii.gz")

            output_warped = os.path.join(subject_dir, output_name)

            if os.path.exists(output_warped):
                print(f"  - skip (exists): {output_warped}")
                continue

            try:
                success = register_to_t2(t2_path, moving_path, output_warped)
                if not success:
                    print(f"  ❌ Failed to register {f}")

            except Exception as e:
                print(f"❌ ERROR {f}: {e}")

    for f in glob.glob(os.path.join(subject_dir, "*.mat")):
        try:
            os.remove(f)
            print(f"  Removed: {f}")
        except:
            pass

    return True

# =========================
def find_subject_dirs(root):
    subjects = []

    for dirpath, _, filenames in os.walk(root):
        t2_patterns = ["_T2.nii.gz", "T2.nii.gz"]
        if any(any(f.endswith(p) or f == p for p in t2_patterns) for f in filenames):
            subjects.append(dirpath)

    return subjects

# =========================
def main():
    print("MRI ROOT:", MRI_ROOT)

    if not os.path.exists(MRI_ROOT):
        print("ROOT NOT FOUND")
        sys.exit(1)

    subjects = find_subject_dirs(MRI_ROOT)

    print("Subjects:", len(subjects))

    ok = 0
    for s in sorted(subjects):
        if process_subject(s):
            ok += 1

    print("\nDONE:", ok, "/", len(subjects))


if __name__ == "__main__":
    main()