"""Exercise OME-TIFF and ImageJ calibration with tiny synthetic images."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import tifffile

from myotube.io import parse_pixel_size


@pytest.mark.parametrize(
    ("size", "unit"), [(650, "nm"), (0.65, "µm"), (0.65, None), (0.00065, "mm")]
)
def test_equivalent_ome_pixel_sizes(tmp_path, size, unit):
    path = tmp_path / "test.ome.tiff"
    meta = {"axes": "YX", "PhysicalSizeX": size, "PhysicalSizeY": size}
    if unit is not None:
        meta.update(PhysicalSizeXUnit=unit, PhysicalSizeYUnit=unit)
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint16), ome=True, metadata=meta)
    with tifffile.TiffFile(path) as tif:
        element = next(e for e in ET.fromstring(tif.ome_metadata).iter()
                       if "PhysicalSizeX" in e.attrib)
        assert float(element.attrib["PhysicalSizeX"]) == pytest.approx(size)
        assert element.get("PhysicalSizeXUnit") == unit
    scale, parsed_unit = parse_pixel_size(str(path))
    assert parsed_unit == "um"
    assert scale == pytest.approx(0.65)


def test_unusable_ome_unit_falls_back(tmp_path, caplog):
    path = tmp_path / "test.ome.tiff"
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint16), ome=True,
                     metadata={"axes": "YX", "PhysicalSizeX": 2, "PhysicalSizeXUnit": "pixel"})
    assert parse_pixel_size(str(path), 0.65) == (0.65, "um")
    assert parse_pixel_size(str(path)) == (1.0, "pixels")
    assert "Unsupported OME pixel size unit" in caplog.text


def test_imagej_micrometre_calibration_unchanged(tmp_path):
    path = tmp_path / "test.tiff"
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint16), imagej=True,
                     resolution=(20 / 13, 20 / 13), metadata={"unit": "um"})
    scale, unit = parse_pixel_size(str(path))
    assert unit == "um"
    assert scale == pytest.approx(0.65)
