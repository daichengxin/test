import numpy as np
import pandas as pd
import pyopenms as oms
from peptdeep.pretrained_models import ModelManager
from peptdeep.mass_spec.match import match_centroid_mz
from peptdeep.model.ms2 import pDeepModel
from alphabase.peptide.fragment import create_fragment_mz_dataframe
from pyopenms import (
    PeptideIdentification,
    ProteinIdentification,
    SpectrumLookup,
    PeptideHit,
    TheoreticalSpectrumGenerator,
)
import re
import spectrum_utils.spectrum as sus

def _get_targets_for_psm(
        b_frag_mzs: np.array,
        y_frag_mzs: np.array,
        spectrum,
        ms2_tolerance: float
):
    """
    Get targets for a PSM from a spectrum.

    Parameters
    ----------
    psm
        The PSM to get targets for.
    spectrum
        The spectrum to get targets from.
    encoder
        The encoder to use for peptide and peptidoform encoding.
    ms2_tolerance
        The MS2 tolerance to use.
    model
        The model name.
    ion_types
        The ion types to use.

    Returns
    -------
    Tuple[Optional[np.ndarray], Dict[str, np.ndarray]]
        A tuple containing the encoded peptidoform and the targets.
    """

    # if ms2_tolerance:
    #     spec_mz_tols = spec_mzs * tol * 1e-6
    # else:
    # print(spectrum.mz)
    # print(ms2_tolerance)  # 0.05
    mz = spectrum.get_peaks()[0]
    intensity = spectrum.get_peaks()[1]
    spec_mz_tols = np.full_like(mz, ms2_tolerance)

    b_matched_idxes = match_centroid_mz(mz, b_frag_mzs, spec_mz_tols).reshape(-1)
    b_matched_intens = intensity[b_matched_idxes]
    b_matched_intens[b_matched_idxes == -1] = 0

    y_matched_idxes = match_centroid_mz(mz, y_frag_mzs, spec_mz_tols).reshape(-1)
    y_matched_intens = intensity[y_matched_idxes]
    y_matched_intens[y_matched_idxes == -1] = 0
    max_intensity = max(np.max(b_matched_intens), np.max(y_matched_intens))

    if max_intensity == 0:
        return b_matched_intens, y_matched_intens
    return b_matched_intens / max_intensity, y_matched_intens / max_intensity

import os
psms_df = pd.read_csv("test_peptdeep.csv")
psms_df = psms_df[psms_df["is_decoy"] == 0]
psms_df["mods"] = psms_df["mods"].fillna("").astype(str)
psms_df["mod_sites"] = psms_df["mod_sites"].fillna("").astype(str)
psms_df["sequence"] = psms_df["sequence"].astype(str)

model = pDeepModel(mask_modloss=True, device="cpu")
model.load(os.path.join("tests/test_data/pretrained_models/generic/", "ms2.pth"))
theoretical_mz_df = create_fragment_mz_dataframe(psms_df, ['b_z1', 'y_z1', 'b_z2', 'y_z2'])
predict_int_df = model.predict(psms_df)
# psms_df.to_csv("test_peptdeep.csv", index=None)
precusor_df = psms_df

# model_mgr = ModelManager(mask_modloss=True, device="cpu")
# model_mgr.load_installed_models("generic")
# predictions = model_mgr.predict_all(precursor_df=psms_df, predict_items=["ms2"],
#                                     frag_types=['b_z1', 'y_z1', 'b_z2', 'y_z2'],
#                                     process_num=1)
# precusor_df, predict_int_df, theoretical_mz_df = predictions["precursor_df"], predictions[
#     "fragment_intensity_df"], predictions["fragment_mz_df"]

precusor_df.sort_values(by="score", inplace=True, ascending=True)
precusor_df = precusor_df.head(int(precusor_df.shape[0] * 0.2))
precusor_df.drop(columns=["frag_start_idx", "frag_stop_idx"])

exp = oms.MSExperiment()
oms.MzMLFile().load("tests/test_data/HF2_8379_RST_10_phos_281118.mzML", exp)

lookup = SpectrumLookup()
if "spectrum=" in exp.getSpectrum(0).getNativeID():
    lookup.readSpectra(exp, "spectrum=(?<SCAN>\\d+)")
else:
    lookup.readSpectra(exp, "scan=(?<SCAN>\\d+)")

mods_dict = {"Acetyl": "[+42.0367]-", "Deamidated": "[+0.9848]", "Phospho": "[+79.9799]", "Carbamidomethyl": "[+57.0513]",
        "Oxidation": "[+15.9994]"}

res = []
j = 0
for rd, row in precusor_df.iterrows():
    matches = re.findall(r"(spectrum|scan)=(\d+)", row["provenance_data"].split("_")[0])
    scan_number = int(matches[0][1])

    index = lookup.findByScanNumber(scan_number)
    spectrum = exp.getSpectrum(index)
    b_cols = [col for col in theoretical_mz_df.columns if col.startswith('b')]
    y_cols = [col for col in theoretical_mz_df.columns if col.startswith('y')]

    mz = theoretical_mz_df.iloc[row["frag_start_idx"]:row["frag_stop_idx"], ]
    print(mz)
    b_array_1d = mz[b_cols].values.flatten()
    y_array_1d = mz[y_cols].values.flatten()


    b_targets, y_targets = _get_targets_for_psm(
        b_array_1d, y_array_1d, spectrum, 0.05
    )

    # mz_array = spectrum.get_peaks()[0]
    # intensity_array = spectrum.get_peaks()[1]
    # usi_spectrum = sus.MsmsSpectrum(identifier="one", precursor_mz=spectrum.getPrecursors()[0].getMZ(),
    #                                 precursor_charge=row["charge"],
    #                                 mz=mz_array, intensity=intensity_array)
    # prefix = 0
    # peptideform = row["sequence"]
    # mods_sites, mods = row["mod_sites"].split(";"), row["mods"].split(";")
    # for i in range(len(mods_sites)):
    #     if mods_sites[i] == "":
    #         continue
    #     try:
    #         m = int(mods_sites[i])
    #     except Exception as e:
    #         print(mods_sites)
    #     n = mods[i]
    #     if m == 0:
    #         peptideform = "[+42.0367]-" + peptideform
    #         prefix += len("[+42.0367]-")
    #     else:
    #         peptideform = peptideform[:m+prefix] + mods_dict[n.split("@")[0]] + peptideform[m+prefix:]
    #         prefix += len(mods_dict[n.split("@")[0]])
    #
    # print(peptideform)
    # usi_spectrum.annotate_proforma(
    #     peptideform,
    #     fragment_tol_mass=0.05,
    #     fragment_tol_mode="Da",
    #     ion_types="by",
    # )
    #
    # peak_annotate = []
    # for idx in range(len(usi_spectrum.mz)):
    #     if str(usi_spectrum.annotation[idx]) != "?":
    #         peak_annotate.append(
    #             f"({usi_spectrum.mz[idx]:.4f},{usi_spectrum.intensity[idx]:.2f},{str(usi_spectrum.annotation[idx])})")
    # annotations = ";".join(peak_annotate)
    # print(annotations)

    # tsg = TheoreticalSpectrumGenerator()
    # spec = oms.MSSpectrum()
    # peptide = oms.AASequence.fromString()
    #
    # # Generate b- and y-ions (can be extended for other ion types)
    # tsg.getSpectrum(spec, peptide, 1, 2)
    #
    # theoretical_mzs = [peak.getMZ() for peak in spec]
    # print(theoretical_mzs)

    predict_intensity = predict_int_df.iloc[row["frag_start_idx"]:row["frag_stop_idx"], ]

    b_pred = predict_intensity[b_cols].values.flatten()
    y_pred = predict_intensity[y_cols].values.flatten()
    # print(b_pred)
    # print(y_pred)

    pred_int = np.concatenate((b_pred, y_pred))
    obs_int = np.concatenate((b_targets, y_targets))
    correlation = np.corrcoef(pred_int, obs_int)[0][1]
    res.append(correlation)

print(np.median(res))
print(len([i for i in res if i > 0.7]))



