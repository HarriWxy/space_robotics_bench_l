"""Prepare a metric soil patch from the Chang'e-4 day 9/10 DOM and DTM."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window, bounds

SOURCE_URL = "https://doi.org/10.5281/zenodo.7645560"
CREDIT = "Li, Fa & Jia (2023), Chang'e-4 / Yutu-2, lunar days 9 and 10"


def estimate_relative_reflectance(
    rgb: np.ndarray, z: np.ndarray, gsd: float
) -> np.ndarray:
    """Estimate a restrained grayscale multiplier from a single illuminated mosaic."""
    # No calibrated response curve accompanies this product. Approximate sRGB
    # decoding, then fit the dominant directional shading within this crop.
    code = rgb.astype(np.float32) / 255
    linear = np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4)
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    log_i = np.log(np.maximum(luminance, 1e-5))
    dr, dx = np.gradient(cv2.GaussianBlur(z, (0, 0), 1.5), gsd)
    low, mid, high = np.percentile(log_i, (3, 15, 97))
    if high <= low:
        raise ValueError(
            "The DOM crop has too little variation to estimate reflectance."
        )
    valid = (log_i > low) & (log_i < high)
    design = np.column_stack((dx[valid], dr[valid], np.ones(valid.sum())))
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("The crop lacks independent slopes for the lighting fit.")
    weights = np.ones(len(design))
    values = log_i[valid]
    for _ in range(4):
        w = np.sqrt(weights)
        fit, *_ = np.linalg.lstsq(design * w[:, None], values * w, rcond=None)
        err = np.abs(values - design @ fit)
        weights = np.minimum(1, max(1e-5, 2 * np.median(err)) / np.maximum(err, 1e-5))
    residual = (log_i - (fit[0] * dx + fit[1] * dr + fit[2])).astype(np.float32)
    # Dark/cast-shadow pixels contribute no color cue. Remove slowly varying
    # exposure from the remaining residual and cap its influence when relit.
    confidence = np.clip((log_i - low) / max(mid - low, 1e-5), 0, 1)
    sigma = 0.18 / gsd
    local_mean = cv2.GaussianBlur(residual * confidence, (0, 0), sigma) / np.maximum(
        cv2.GaussianBlur(confidence, (0, 0), sigma), 1e-5
    )
    return np.exp(
        0.5 * confidence * np.clip(residual - local_mean, -0.35, 0.35)
    ).astype(np.float32)


def prepare(
    args: argparse.Namespace,
    *,
    soil_rgb_gain: tuple[float, ...] | None = None,
    exposed_rgb_gain: tuple[float, ...] | None = None,
) -> None:
    def raster(path: Path, kind: str) -> str:
        name = f"CE-4_Day 9 & 10_{kind}_5 mm.tif"
        if path.is_dir():
            for candidate in (path / name, path / kind / name):
                if candidate.is_file():
                    return str(candidate)
            raise ValueError(f"Cannot find {name} under {path}.")
        if path.suffix.lower() == ".zip":
            return f"/vsizip/{path.resolve()}/{kind}/{name}"
        return str(path)

    col, row = args.origin_px
    side = args.side_px
    if (
        any(type(i) is not int for i in (col, row, side))
        or min(col, row) < 0
        or side < 2
        or np.shape(args.center_xy_m) != (2,)
        or not np.isfinite(args.center_xy_m).all()
    ):
        raise ValueError("Check the source window and scene centre.")
    gains = {}
    for name, value in (
        ("soil_rgb_gain", soil_rgb_gain),
        ("exposed_rgb_gain", exposed_rgb_gain),
    ):
        if value is not None:
            gain = np.asarray(value, dtype=np.float32)
            if (
                gain.shape != (3,)
                or not np.isfinite(gain).all()
                or not np.all((0 <= gain) & (gain <= 4))
            ):
                raise ValueError(f"{name} must be three linear RGB gains in [0, 4].")
            gains[name] = gain
    window = Window(col, row, side, side)
    with (
        rasterio.open(raster(args.dom, "DOM")) as dom,
        rasterio.open(raster(args.dtm, "DTM")) as dtm,
    ):
        if (dom.shape, dom.crs, dom.transform) != (dtm.shape, dtm.crs, dtm.transform):
            raise ValueError("The DOM and DTM must share the same pixel grid.")
        gsd = dtm.transform.a
        if not np.allclose(
            (gsd, dtm.transform.e, dtm.transform.b, dtm.transform.d),
            (0.005, -0.005, 0, 0),
        ):
            raise ValueError("Expected the 5 mm north-up day 9/10 product.")
        if col + side > dtm.width or row + side > dtm.height:
            raise ValueError("The source window lies outside the survey.")
        z = dtm.read(1, window=window, masked=True)
        photo = dom.read((1, 2, 3), window=window, masked=True)
        if (
            np.ma.getmaskarray(z).any()
            or np.ma.getmaskarray(photo).any()
            or not np.isfinite(z.data).all()
            or np.any(np.all(photo.data == 0, axis=0))
        ):
            raise ValueError("The crop includes missing survey pixels.")
        flat_fill = np.all(photo.data == 128, axis=0).astype(np.uint8)
        if cv2.erode(flat_fill, np.ones((9, 9), np.uint8)).any():
            raise ValueError("The DOM crop overlaps a gray fill area.")
        source_bounds = bounds(window, dtm.transform)
        crop_transform = dtm.window_transform(window)
    # Remove just the local plane so the scene supplies the overall slope.
    # Use centred pixel coordinates in metres, positive north and east.
    axis = (np.arange(side) + 0.5 - 0.5 * side) * gsd
    x, y = np.meshgrid(axis, -axis)
    design = np.column_stack((x.ravel(), y.ravel(), np.ones(side**2)))
    plane, *_ = np.linalg.lstsq(design, z.data.ravel(), rcond=None)
    height = (z.data - (plane[0] * x + plane[1] * y + plane[2])).astype(np.float32)
    # Fine diagonal reconstruction ripples are visible under raking light.
    # Retain the unfiltered survey for inspection alongside the render sample.
    height = cv2.GaussianBlur(height, (0, 0), 0.015 / gsd)
    args.output.mkdir(exist_ok=True, parents=True)
    fields = {
        "height_m": height,
        "texel_size_m": gsd,
        "center_xy_m": np.asarray(args.center_xy_m),
        "source": f"{CREDIT}. {SOURCE_URL}, window (column, row, width, height) {col, row, side, side}. CC BY 4.0.",
    }
    ratio = estimate_relative_reflectance(photo.data, z.data, gsd)
    np.savez_compressed(args.output / "patch.npz", **fields)
    fields["source"] += " Relative grayscale estimated from the DOM, uncalibrated."
    np.savez_compressed(
        args.output / "patch_estimated_reflectance.npz",
        **fields,
        relative_reflectance=ratio,
    )
    if gains:
        np.savez_compressed(
            args.output / "patch_color.npz",
            **fields,
            relative_reflectance=ratio,
            **gains,
        )
    Image.fromarray(np.moveaxis(photo.data, 0, -1)).save(args.output / "orthophoto.png")
    with rasterio.open(
        args.output / "survey_height.tif",
        "w",
        driver="GTiff",
        width=side,
        height=side,
        count=1,
        dtype="float32",
        transform=crop_transform,
        compress="deflate",
    ) as raw:
        raw.write(z.data, 1)
    info = {
        "source": CREDIT,
        "source_url": SOURCE_URL,
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "archive_member_crc32_published": {"DOM": "3f8bb890", "DTM": "6395e65a"},
        "associated_studies": [
            "https://doi.org/10.1029/2022JE007703",
            "https://doi.org/10.1029/2021GL094931",
            "https://doi.org/10.1016/j.epsl.2020.116666",
            "https://doi.org/10.1029/2020GL089499",
            "https://doi.org/10.1007/s11433-014-5612-0",
            "https://doi.org/10.1016/j.icarus.2022.114943",
        ],
        "window_col_row_width_height_px": [col, row, side, side],
        "source_bounds_west_south_east_north_m": source_bounds,
        "texel_size_m": gsd,
        "coordinate_system": "Local survey grid. XY and elevation are interpreted in metres from the study; the TIFF does not declare a CRS or a vertical-unit tag.",
        "width_m": side * gsd,
        "scene_center_xy_m": args.center_xy_m,
        "removed_plane_east_slope_north_slope_center_height_m": plane.tolist(),
        "residual_height_percentiles_5_50_95_m": np.percentile(
            height, (5, 50, 95)
        ).tolist(),
        "processing": "Co-registered crop. Removed a plane from the heights and filtered fine reconstruction ripples with a 15 mm Gaussian sigma. The original survey heights and illuminated orthophoto are also supplied. patch.npz contains render heights only.",
        "reflectance_estimate": "Optional, uncalibrated grayscale multiplier. Assumed sRGB decoding, robust log-luminance versus local slopes, attenuation of shadows, 0.18 m local exposure correction, and capped contrast. Absolute albedo and fine-scale shadow separation are unknown.",
        "estimated_reflectance_ratio_range": [float(ratio.min()), float(ratio.max())],
    }
    if gains:
        info["artistic_color_linear_rgb"] = {
            name.removesuffix("_rgb_gain"): value.tolist()
            for name, value in gains.items()
        }
    (args.output / "source.json").write_text(json.dumps(info, indent=2) + "\n")


def prepare_regions(args: argparse.Namespace) -> None:
    regions = json.loads(args.regions.read_text())
    if not isinstance(regions, dict) or not regions:
        raise ValueError("Expected a JSON object with one entry per named region.")
    keys = {"origin_px", "side_px", "center_xy_m", "soil_rgb_gain", "exposed_rgb_gain"}
    for name, settings in regions.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not isinstance(settings, dict):
            raise ValueError(f"Invalid region entry: {name!r}")
        if set(settings) != keys or any(value is None for value in settings.values()):
            raise ValueError(f"Region {name!r} must define {sorted(keys)}.")
    # Complete all crop and palette checks before publishing any of the regions.
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as work:
        staging = Path(work)
        for name, settings in regions.items():
            crop = argparse.Namespace(
                dom=args.dom,
                dtm=args.dtm,
                output=staging / name,
                origin_px=settings["origin_px"],
                side_px=settings["side_px"],
                center_xy_m=settings["center_xy_m"],
            )
            prepare(
                crop,
                soil_rgb_gain=settings["soil_rgb_gain"],
                exposed_rgb_gain=settings["exposed_rgb_gain"],
            )
        files = list(staging.glob("*/*"))
        for file in files:
            target = args.output / file.relative_to(staging)
            target.parent.mkdir(exist_ok=True)
            if target.is_dir() or target.parent.is_symlink():
                raise ValueError(f"Cannot publish crop file at {target}.")
        for file in files:
            file.replace(args.output / file.relative_to(staging))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dom",
        required=True,
        type=Path,
        help="DOM GeoTIFF, extracted folder, or DOM.zip",
    )
    parser.add_argument(
        "--dtm",
        required=True,
        type=Path,
        help="DTM GeoTIFF, extracted folder, or DTM.zip",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--origin-px", nargs=2, type=int, metavar=("COL", "ROW"))
    parser.add_argument("--side-px", type=int)
    parser.add_argument("--center-xy-m", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument(
        "--regions",
        type=Path,
        help="Read crop windows, scene positions, and RGB gains from a JSON file.",
    )
    args = parser.parse_args()
    if args.regions:
        if any(i is not None for i in (args.origin_px, args.side_px, args.center_xy_m)):
            parser.error(
                "Set origin, size and scene centre in the file supplied to --regions."
            )
        prepare_regions(args)
    else:
        args.origin_px = args.origin_px or (470, 710)
        args.side_px = 640 if args.side_px is None else args.side_px
        args.center_xy_m = args.center_xy_m or (2.3, -2.6)
        prepare(args)
