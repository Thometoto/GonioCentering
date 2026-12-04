import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from goniocentering import GonioCentering


def read_scan(folder):
    """Read the measured chi angle and image path for each recorded view."""
    with (folder / "angles.csv").open(encoding="utf-8-sig", newline="") as file:
        return {
            float(row["readback_deg"]): folder / row["image"]
            for row in csv.DictReader(file)
        }


def load_image(path):
    with Image.open(path) as image:
        return image.convert("L")


def main(folder):
    images = read_scan(folder)
    if len(images) < 4:
        print("At least four distinct angles are required.")
        return

    centering = GonioCentering(
        chi_motor=None,
        camera=None,
        n_images=5,
        chi_range=(min(images), max(images)),
    )

    # Select the fragment on the recorded image closest to zero degrees.
    ref_angle = min(images, key=abs)
    ref_image = load_image(images[ref_angle])
    ref_center = centering.find_sample(ref_image)

    if ref_center is None:
        print("Click inside the sample on the reference image.")
        ref_center = centering.select_sample(ref_image)
    if ref_center is None:
        print("No sample selected.")
        return

    measurements = [(ref_angle, ref_center)]
    remaining = set(images) - {ref_angle}

    # Match the planned scan angles to the angles available in the folder.
    initial = {min(images, key=lambda a: abs(a - target))
               for target in centering.scan_angles()}
    angles = sorted(initial - {ref_angle})

    while angles:
        views = [(angle, load_image(images[angle])) for angle in angles]
        masks = centering.track_scan(ref_image, ref_angle, views)

        for (angle, _), mask in zip(views, masks):
            remaining.remove(angle)
            if mask is None or not mask.any():
                print(f"Chi {angle:+.1f}°: sample not found")
                continue

            rows, columns = mask.nonzero()
            x, y = columns.mean(), rows.mean()
            measurements.append((angle, (x, y)))
            print(f"Chi {angle:+.1f}°: x={x:.1f}, y={y:.1f} px")

        target = centering.rotation_center(measurements)
        if target is not None:
            break
        if not remaining:
            print("All recorded images were used. No reliable rotation center found.")
            return

        # Try an angle far from the views where the fragment was found.
        def angular_gap(angle):
            return min(abs((angle - seen + 180) % 360 - 180)
                       for seen, _ in measurements)

        extra = max(sorted(remaining), key=angular_gap)
        print(f"Trying one more image at chi = {extra:+.1f}°")
        angles = [extra]

    x, y = target
    print(f"Rotation center: x={x:.1f}, y={y:.1f} px")

    plt.imshow(ref_image, cmap="gray")
    plt.contour(centering.mask, levels=[0.5], colors="lime", linewidths=1)
    plt.plot(*ref_center, ".", color="lime", label="Sample center")
    plt.plot(x, y, "+", color="orange", markersize=16, label="Rotation center")
    plt.title(f"Reference image at chi = {ref_angle:+.1f}°")
    plt.legend()
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "chi_20261201_142901_22zroiw5"
    main(folder)