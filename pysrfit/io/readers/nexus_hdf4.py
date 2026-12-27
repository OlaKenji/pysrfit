"""Adapt legacy NeXus Vgroups to the HDF5 reader, using optional pyhdf."""
from __future__ import annotations

import numpy as np

from ..base import UnsupportedFormatError


def copy_hdf4_nexus(path, target, *, inspect: bool):
    """Copy the muon entry, skipping unrelated acquisition logs."""
    try:
        import pyhdf.V  # Registers the Vgroup interface used by HDF.vgstart().
        from pyhdf.HDF import HDF, HDF4Error
        from pyhdf.SD import SD
    except (ImportError, OSError, ValueError) as exc:
        raise UnsupportedFormatError(
            "Legacy HDF4 NeXus requires a compatible installation of the optional pyhdf package. "
            'Run python -m pip install "pysrfit[legacy-nexus]" in the Python environment '
            "that runs PySRFit, then restart the app. You can also use an HDF5 NeXus export "
            "that preserves each period.") from exc

    # HDF4 tags from htags.h. pyhdf exposes these only through its C bindings.
    dataset_tag = 720  # DFTAG_NDG
    group_tag = 1965   # DFTAG_VG
    group_classes = {
        "nxentry", "nxdata", "nxinstrument", "nxdetector", "nxsample",
        "nxsource", "nxbeam", "nxuser", "nxcollection", "nxperiod", "nxperiods",
    }

    hdf = HDF(str(path))
    try:
        sds = SD(str(path))
        try:
            groups = hdf.vgstart()
            try:
                def copy_group(ref, parent):
                    group = groups.attach(ref)
                    try:
                        if group._class.casefold() not in group_classes:
                            return
                        dest = parent.create_group(group._name)
                        dest.attrs["NX_class"] = group._class
                        for tag, member_ref in group.tagrefs():
                            if tag == group_tag:
                                copy_group(member_ref, dest)
                            elif tag == dataset_tag:
                                dataset = sds.select(sds.reftoindex(member_ref))
                                try:
                                    name, rank, shape, _, _ = dataset.info()
                                    if inspect and name == "counts" and rank >= 2:
                                        field = dest.create_dataset(name, shape=shape, dtype="i4")
                                    else:
                                        data = np.asarray(dataset.get())
                                        if data.dtype.kind == "S" and data.dtype.itemsize == 1:
                                            data = data.tobytes().rstrip(b"\x00")
                                        field = dest.create_dataset(name, data=data)
                                    for key, value in dataset.attributes().items():
                                        field.attrs[key] = value
                                finally:
                                    dataset.endaccess()
                    finally:
                        group.detach()

                ref = -1
                while True:
                    try:
                        ref = groups.getid(ref)
                    except HDF4Error:
                        break
                    group = groups.attach(ref)
                    try:
                        is_entry = group._class == "NXentry"
                    finally:
                        group.detach()
                    if is_entry:
                        copy_group(ref, target)
            finally:
                groups.end()
        finally:
            sds.end()
    finally:
        hdf.close()
