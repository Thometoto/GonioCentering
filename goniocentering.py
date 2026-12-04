"""Sample detection, chi acquisition and rotation-center estimation for FluoX."""
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image, ImageFilter, ImageOps


class GonioCentering:
    def __init__(self, chi_motor, camera, n_images=5, chi_range=(-144, 144)):
        self.chi_motor = chi_motor
        self.camera = camera
        self.n_images = n_images
        self.chi_range = chi_range
        self.axis_height_fraction = 0.5
        self.axis_band_px = 12
        self.model = self.processor = self.mask = self.session = None
        self.cancel = Event()

    def _check_stop(self):
        if self.cancel.is_set():
            raise InterruptedError("Scan stopped.")

    def capture_image(self, timeout=15):
        first_number = self.camera.snapshot()[0]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_stop()
            number, frame, status = self.camera.snapshot()
            if not self.camera.running or status.startswith("Error:"):
                raise RuntimeError(f"Basler: {status}")
            if number > first_number and frame is not None:
                return Image.fromarray(frame).copy()
            time.sleep(0.02)
        raise TimeoutError("No new Basler frame.")

    def capture_at(self, angle, timeout=600):
        self._check_stop()
        motor = self.chi_motor
        motor.move("chi", angle)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                self._check_stop()
                state = motor.snapshot()
                chi = state["axes"]["chi"]
                error = chi["error"] or state["error"]
                if error:
                    raise RuntimeError(error)
                position = chi["position"]
                if not chi["busy"] and position is not None and abs(position - angle) <= 0.05:
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError(f"Chi did not reach {angle} degrees.")
        except (Exception, KeyboardInterrupt):
            motor.stop("chi")
            stop_deadline = time.monotonic() + 10
            while motor.snapshot()["axes"]["chi"]["busy"]:
                if time.monotonic() >= stop_deadline:
                    raise RuntimeError("Could not confirm that chi stopped.")
                time.sleep(0.05)
            raise
        self.cancel.wait(0.5)
        return position, self.capture_image()

    def scan_angles(self):
        low, high = self.chi_range
        if self.n_images < 4 or low >= high:
            raise ValueError("Use at least four positions and an increasing chi range.")
        return np.linspace(low, high, self.n_images).tolist()

    def _check_limits(self, angles):
        bounds = self.chi_motor.snapshot()["axes"]["chi"]["limits"]
        if not bounds or min(angles) < bounds[0] or max(angles) > bounds[1]:
            raise ValueError(f"Requested travel exceeds Newport limits {bounds}.")

    def acquire_scan(self):
        angles = self.scan_angles()
        self._check_limits(angles)
        return [self.capture_at(angle) for angle in angles]

    @staticmethod
    def _sam_image(image):
        return ImageOps.autocontrast(image.convert("L")).convert("RGB")

    @staticmethod
    def _center(mask):
        if mask is None:
            return None
        rows, columns = np.nonzero(mask)
        if not columns.size:
            return None
        return float(columns.mean()), float(rows.mean())

    def _segment_at(self, image, point):
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        if self.model is None:
            path = Path(__file__).resolve().parent / "models" / "sam2.1-hiera-small"
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = Sam2VideoProcessor.from_pretrained(path, local_files_only=True)
            self.model = Sam2VideoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
        self.session = self.processor.init_video_session(inference_device=self.device)
        self.processor.add_inputs_to_inference_session(
            inference_session=self.session, frame_idx=0, obj_ids=1,
            input_points=[[[list(point)]]], input_labels=[[[1]]],
            original_size=(image.height, image.width),
        )
        return self._predict(image, 0)

    def _predict(self, image, index):
        import torch

        with torch.inference_mode():
            self.session.cache.clear_all()
            pixels = self.processor(images=image, return_tensors="pt").pixel_values
            result = self.model(inference_session=self.session, frame=pixels, frame_idx=index)
            output = self.processor.post_process_masks(
                [result.pred_masks], original_sizes=[(image.height, image.width)], binarize=True
            )
            return output[0][0, 0].cpu().numpy()

    def find_sample(self, image):
        self.mask = None
        image = self._sam_image(image)
        location = self._locate_sample(image)
        if location is None or location[0] is None:
            return None
        point, bounds = location
        mask = self._segment_at(image, point)
        if self._mask_in_holder(mask, *bounds, point):
            self.mask = mask
        return self._center(self.mask)

    def select_sample(self, image, point=None):
        self.mask = None
        if point is None:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.imshow(image, cmap="gray")
            ax.set_title("Click inside the sample, or press Enter to cancel")
            clicks = fig.ginput(1, timeout=0)
            plt.close(fig)
            if not clicks:
                return None
            point = clicks[0]
        x, y = map(round, point)
        if not (0 <= x < image.width and 0 <= y < image.height):
            return None
        mask = self._segment_at(self._sam_image(image), (x, y))
        if mask[y, x]:
            self.mask = mask
        return self._center(self.mask)

    def track_sample(self, image):
        """Return (center, mask) for a live image, or None if tracking fails."""
        if self.mask is None:
            return None
        prepared = self._sam_image(image)
        mask = self._predict(prepared, 1)
        location = self._locate_sample(prepared)
        if location is not None and not self._mask_in_holder(mask, *location[1], None):
            return None
        center = self._center(mask)
        return (center, mask) if center is not None else None

    def track_scan(self, reference_image, reference_angle, views):
        import torch

        if self.mask is None:
            raise ValueError("Select a sample first.")
        images = [image for _, image in views]
        ref = sum(angle < reference_angle for angle, _ in views)
        images.insert(ref, reference_image)
        frames = [self._sam_image(image) for image in images]
        masks = [None] * len(frames)
        with torch.inference_mode():
            session = self.processor.init_video_session(video=frames, inference_device=self.device)
            self.processor.add_inputs_to_inference_session(
                inference_session=session, frame_idx=ref, obj_ids=1, input_masks=self.mask
            )
            for reverse in (False, True):
                for output in self.model.propagate_in_video_iterator(
                    session, start_frame_idx=ref, reverse=reverse
                ):
                    self._check_stop()
                    i = output.frame_idx
                    if i != ref:
                        size = (images[i].height, images[i].width)
                        mask = self.processor.post_process_masks(
                            [output.pred_masks], original_sizes=[size], binarize=True
                        )
                        masks[i] = mask[0][0, 0].cpu().numpy()
        masks.pop(ref)
        return masks

    def _measure(self, reference, views, on_view):
        masks = self.track_scan(*reference, views)
        measurements = []
        for (angle, image), mask in zip(views, masks):
            center = self._center(mask)
            if on_view:
                on_view(angle, image, mask)
            if center is not None:
                measurements.append((angle, center))
        return measurements

    def complete_scan(self, reference_image, reference_angle, measurements, on_view=None):
        angles = self.scan_angles()
        if angles[-1] - angles[0] < 180:
            raise ValueError("The scan must cover at least 180 degrees.")
        midpoints = [(a + b) / 2 for a, b in zip(angles, angles[1:])]
        measurements = list(measurements)
        for angle in cycle(midpoints[::-1] + angles):
            self._check_stop()
            target = self.rotation_center(measurements)
            if target is not None:
                return target
            view = self.capture_at(angle)
            extra = self._measure((reference_image, reference_angle), [view], on_view)
            if extra:
                measurements = [item for item in measurements if abs(item[0] - view[0]) > 0.1]
                measurements.extend(extra)

    def scan(self, pick_point=None, on_view=None):
        """Find the target and return chi to zero. Callbacks are optional for a GUI."""
        self._check_stop()
        angles = self.scan_angles()
        if angles[-1] - angles[0] < 180:
            raise ValueError("The scan must cover at least 180 degrees.")
        self._check_limits([0, *angles])
        reference_angle, image = self.capture_at(0)
        if self.find_sample(image) is None:
            point = pick_point(image) if pick_point else None
            if pick_point and point is None:
                return None
            if self.select_sample(image, point) is None:
                return None
        if on_view:
            on_view(reference_angle, image, self.mask)

        # Analyze the negative angles while the motor acquires the positive angles.
        groups = ([a for a in angles if a < reference_angle],
                  [a for a in angles if a >= reference_angle])
        jobs = []
        with ThreadPoolExecutor(max_workers=1) as sam:
            for group in groups:
                if group:
                    views = [self.capture_at(angle) for angle in group]
                    jobs.append(sam.submit(self._measure, (image, reference_angle), views, on_view))
            measurements = [item for job in jobs for item in job.result()]
        target = self.complete_scan(image, reference_angle, measurements, on_view)
        self.capture_at(0)
        return target

    def _locate_sample(self, image):
        """Find the holder across the horizontal axis, then search its interior for the fragment."""
        axis = round((image.height - 1) * self.axis_height_fraction)
        if axis < 40 or axis + 40 >= image.height:
            return None
        strip = image.crop((0, axis-40, image.width, axis+41)).convert("L")
        pixels = np.asarray(strip.filter(ImageFilter.GaussianBlur(3)), dtype=float)

        # Compare each row with its background, so a horizontal guide line does not define the ring.
        contrast = np.abs(pixels - np.median(pixels, axis=1, keepdims=True))
        profile = np.median(contrast, axis=0)
        columns = np.flatnonzero(profile > max(5, 0.16 * profile.max()))
        if columns.size == 0:
            return None
        # Join the two sides of the holder across a dark gap. Reject clipped or ambiguous holders.
        groups = np.split(columns, np.flatnonzero(np.diff(columns) > 32) + 1)
        # A shaded image border can form another band as wide as the ring.
        # Only complete candidates count when deciding whether the holder is ambiguous.
        holders = [(g[0], g[-1]) for g in groups
                   if g[0] >= 3 and g[-1] < image.width - 3 and 25 <= g[-1] - g[0] <= 220]
        if len(holders) != 1:
            return None
        left, right = holders[0]

        # Look near the axis and away from the rim. A seed needs brighter material on both sides.
        margin = (right - left) // 5
        inner_left, inner_right = left + margin, right - margin
        band = pixels[40-self.axis_band_px:41+self.axis_band_px]
        patch = band[:, inner_left:inner_right+1]
        left_light = np.percentile(band[:, left-3:inner_left+1], 85)
        right_light = np.percentile(band[:, inner_right:right+4], 85)
        darkness = min(left_light, right_light) - patch
        strongest = darkness.max()
        bounds = (left, right, axis)
        if strongest < 7:
            return None, bounds  # SAM may still track an already selected fragment.
        rows, cols = np.where(darkness >= max(7, 0.8 * strongest))
        distance = (cols - np.median(cols))**2 + (rows - self.axis_band_px)**2
        best = np.argmin(distance)
        seed = int(inner_left + cols[best]), int(axis - self.axis_band_px + rows[best])
        return seed, bounds

    def _mask_in_holder(self, mask, left, right, axis, seed):
        """Require the mask to cross the axis inside the opening and stay near the ring."""
        margin = (right - left) // 5
        on_axis = mask[axis-self.axis_band_px:axis+self.axis_band_px+1, left+margin:right-margin+1]
        if not on_axis.any():
            return False
        if seed is not None:
            x, y = seed
            if not mask[y-3:y+4, x-3:x+4].any():
                return False
        in_holder = mask[max(0, axis-75):axis+76, left:right+1]
        return in_holder.sum() >= 0.8 * mask.sum()

    @staticmethod
    def rotation_center(measurements):
        """Return a cross only when enough angles agree on the same rotation center."""
        if len(measurements) < 4:
            return None
        angles, centers = zip(*measurements)
        centers = np.asarray(centers)
        phase = np.radians(angles)
        design = np.column_stack((np.ones(len(angles)), np.cos(phase), np.sin(phase)))
        keep = np.arange(len(angles))
        # When extra images are available, allow a minority of bad detections.
        minimum = max(5, int(np.ceil(0.8 * len(angles))))
        while True:
            ordered = np.sort(np.asarray(angles)[keep] % 360)
            gaps = np.diff(np.append(ordered, ordered[0] + 360))
            if gaps.max() > 180.1:  # Includes the motor readback tolerance.
                return None
            coefficients = np.linalg.lstsq(design[keep], centers[keep], rcond=None)[0]
            errors = np.linalg.norm(centers[keep] - design[keep] @ coefficients, axis=1)
            if np.sqrt(np.mean(errors**2)) <= 16:  # Same RMS tolerance as the offline analysis.
                return coefficients[0]
            if len(keep) <= minimum:
                return None
            keep = np.delete(keep, np.argmax(errors))

    class FragmentPatch:
        """Match a small SAM image patch near the last known center in the live frame."""

        radius = 16
        search_radius = 24

        def __init__(self, image, center):
            x, y = map(round, center)
            r = self.radius
            self.center = center
            self.offset = center[0] - x, center[1] - y
            self.pattern = None
            if r <= x < image.width - r and r <= y < image.height - r:
                tile = image.crop((x-r, y-r, x+r+1, y+r+1)).convert("L")
                pattern = np.asarray(tile, dtype=np.float32)[::2, ::2]
                if pattern.std() >= 3:
                    pattern = pattern - pattern.mean()
                    self.pattern = pattern / np.linalg.norm(pattern)

        def locate(self, frame, near):
            if self.pattern is None:
                return None
            x, y = map(round, near)
            radius = self.radius
            margin = radius + self.search_radius
            height, width = frame.shape[:2]
            left, top = max(0, x - margin), max(0, y - margin)
            right, bottom = min(width, x + margin + 1), min(height, y + margin + 1)
            side = 2 * radius + 1
            if right - left < side or bottom - top < side:
                return None
            crop = Image.fromarray(frame[top:bottom, left:right]).convert("L")
            gray = np.asarray(crop, dtype=np.float32)
            windows = np.lib.stride_tricks.sliding_window_view(gray, (side, side))[:, :, ::2, ::2]
            # Subtract the local mean and normalize to compare patches across lighting changes.
            # Each candidate window has shape (rows, columns); y and x index the candidates.
            sums = windows.sum(axis=(2, 3))
            energy = np.einsum("yxij,yxij->yx", windows, windows) - sums**2 / self.pattern.size
            scores = np.einsum("yxij,ij->yx", windows, self.pattern)
            scores /= np.sqrt(np.maximum(energy, 1))
            row, col = np.unravel_index(scores.argmax(), scores.shape)
            best = scores[row, col]
            # Reject a second, similarly strong match away from the peak.
            scores[max(0, row-4):row+5, max(0, col-4):col+5] = -1
            if best < 0.78 or best - scores.max() < 0.035:
                return None
            x = left + col + radius + self.offset[0]
            y = top + row + radius + self.offset[1]
            return x, y
