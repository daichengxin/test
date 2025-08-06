"""Read MS2 spectra."""

from pathlib import Path
from typing import Generator

import numpy as np
import pyopenms as oms

from ms2pip.exceptions import UnsupportedSpectrumFiletypeError
from ms2pip.spectrum import ObservedSpectrum


def read_spectrum_file(spectrum_file: str) -> Generator[ObservedSpectrum, None, None]:
    """
    Read MS2 spectra from a supported file format; inferring the type from the filename extension.

    Parameters
    ----------
    spectrum_file
        Path to MGF or mzML file.

    Yields
    ------
    ObservedSpectrum

    Raises
    ------
    UnsupportedSpectrumFiletypeError
        If the file extension is not supported.

    """
    try:
        exp = oms.MSExperiment()
        oms.MzMLFile().load(str(spectrum_file), exp)

    except ValueError:
        raise UnsupportedSpectrumFiletypeError(Path(spectrum_file).suffixes)

    for spectrum in exp.getSpectra():
        precursor = spectrum.getPrecursors()[0]
        obs_spectrum = ObservedSpectrum(
            mz=spectrum.get_mz_array(),
            intensity=spectrum.get_intensity_array(),
            identifier=str(spectrum.getNativeID()),
            precursor_mz=float(),
            precursor_charge=float(spectrum.precursor.charge),
            retention_time=float(spectrum.precursor.rt),
        )
        # Workaround for mobiusklein/mzdata#3
        if (
            obs_spectrum.identifier == ""
            or obs_spectrum.mz.shape[0] == 0
            or obs_spectrum.intensity.shape[0] == 0
        ):
            continue
        yield obs_spectrum
