"""Tau ID scale factors (DeepTau VSjet / VSe / VSmu) and tau energy scale.

  Run 2 UL v15 (2016preVFP, 2016postVFP, 2017, 2018), DeepTau2018v2p5
    VSjet  total syst="up"/"down" == nominal; the uncertainty exists only as
           components X_up / X_down:
             stat1_dm{0,1,10,11}, stat2_dm{0,1,10,11}, stat_highpT_bin{1,2},
             syst_highpT, syst_highpT_extrap, syst_alleras,
             syst_<era>, syst_TES_<era>_dm{0,1,10,11}
           with <era> = 2016_preVFP, 2016_postVFP, 2017, 2018.
           Every component is booked as its own weight variation tauIDvsjet_<component>.
    VSe    inputs (eta, dm, genmatch, wp, syst)
    VSmu   inputs (eta, genmatch, wp, syst)
    TES    inputs (pt, eta, dm, genmatch, id, wp, wp_VSe, syst)

  2024 v15 (Run3-24CDEReprocessingFGHIPrompt-Summer24), DeepTau2018v2p5
    VSjet  total syst="up"/"down" is the full uncertainty (no stat / era / alleras split)
    VSmu   inputs (eta, genmatch, wp, wp_VSe, wp_VSjet, syst); wp_VSjet in Loose, Medium,
           Tight only -> VTight / VVTight are evaluated at Tight
    TES    no decay mode 2 (see dm2IndexErrorWorkaround)
"""
import gzip
import json
import os

import awkward as ak
import correctionlib
import numpy as np
from coffea.analysis_tools import Weights

TAGGER_BY_ERA = {
    "2016": "DeepTau2017v2p1",
    "2017": "DeepTau2017v2p1",
    "2018": "DeepTau2017v2p1",
    "2022": "DeepTau2018v2p5",
    "2023": "DeepTau2018v2p5",
    "2024": "DeepTau2018v2p5",
    "2025": "DeepTau2018v2p5",
}
RUN2_ERAS = ("2016", "2017", "2018")


def _evaluate(corr, values):
    """Evaluate a correction with the arguments taken from `values` by input name."""
    return corr.evaluate(*[values[i.name] for i in corr.inputs])


class tauIDScaleFactors:
    def __init__(self, era: str = '2018', vsjet_wp: str = 'VTight', vse_wp: str = 'VVLoose', vsmu_wp: str = 'VLoose',
                 isAPV=False, isEE=False, isBPix=False, clibhandler=None, nanoAODversion=None):
        assert sum([isAPV, isEE, isBPix]) <= 1, "Multiple incompatible suberas selected as active"
        assert vsmu_wp in ["Tight"], "Tau vsmu_wp may not be in calibrated WPs, double-check and update accordingly"
        assert vse_wp in ["VVLoose", "Tight"], "Tau vse_wp may not be in calibrated WPs, double-check and update accordingly"

        self._era = era
        self.vsjet_wp = vsjet_wp
        self.vse_wp = vse_wp
        self.vsmu_wp = vsmu_wp
        self.isAPV, self.isEE, self.isBPix = isAPV, isEE, isBPix
        self._subera = "_APV" if isAPV else "_EE" if isEE else "_BPix" if isBPix else ""
        self._erasubera = self._era + self._subera

        # NanoAODv15 (Run 2 included) only has DeepTau2018v2p5, and its tau.json is calibrated for it
        self.tagger = "DeepTau2018v2p5" if nanoAODversion == "v15" else TAGGER_BY_ERA[self._era]

        if clibhandler is not None:
            cset = clibhandler.getCorrectionSet("tau")
            tau_json_path = clibhandler.getPath("tau", fallbackNone=True)
        else:
            tau_json_path = os.path.join(os.path.dirname(__file__), "data", "tau_ID_SF", self._erasubera, "tau.json.gz")
            with gzip.open(tau_json_path, "rt") as fh:
                cset = correctionlib.CorrectionSet.from_string(fh.read().strip())

        self.corr_vsjet = cset[f"{self.tagger}VSjet"]
        self.corr_vse = cset[f"{self.tagger}VSe"]
        self.corr_vsmu = cset[f"{self.tagger}VSmu"]
        self.corr_enscale = cset["tau_energy_scale"]

        # Run 2 v15: the VSjet uncertainty only exists split into components (see module docstring)
        self.vsjet_components = []
        if nanoAODversion == "v15" and self._era in RUN2_ERAS:
            self.vsjet_components = self._discover_vsjet_components(tau_json_path)
            if not self.vsjet_components:
                raise RuntimeError(f"tauIDScaleFactors: no VSjet uncertainty components found in "
                                   f"{tau_json_path} for {self.tagger}VSjet; Run 2 v15 up/down are "
                                   f"nominal-only, so the tau ID uncertainty would be lost")

    # ------------------------------------------------------------------ helpers
    def _discover_vsjet_components(self, path):
        """Component names X with both X_up and X_down among the 'syst' keys of <tagger>VSjet."""
        if path is None:
            return []
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(str(path), "rt") as fh:
            corrs = json.load(fh)["corrections"]
        data = [c for c in corrs if c["name"] == f"{self.tagger}VSjet"][0]["data"]
        keys = set()

        def walk(node):
            if isinstance(node, dict):
                if node.get("nodetype") == "category" and node.get("input") == "syst":
                    keys.update(str(k["key"]) for k in node["content"])
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(data)
        return sorted(k[:-3] for k in keys if k.endswith("_up") and k[:-3] + "_down" in keys)

    def _vsmu_wp_vsjet(self):
        """VSjet WP for the VSmu lookup (only used by the Run 3 files, which bin VSmu in VSjet WP)."""
        wp = self.vsjet_wp
        if self._era == "2025":
            # 2025 VSmu SFs are binned in VSjet Medium, Tight and VTight only
            if wp in ['VVVLoose', 'VVLoose', 'VLoose', 'Loose']:
                return 'Medium'
            if wp == 'VVTight':
                return 'VTight'
            return wp
        # 2022-2024: binned in Loose, Medium and Tight only
        return 'Tight' if wp in ['VTight', 'VVTight'] else wp

    @staticmethod
    def _per_event_product(sf_flat, ntaus):
        sf_flat = ak.fill_none(sf_flat, 1.0)
        return ak.prod(ak.unflatten(sf_flat, ntaus), axis=-1)

    # ------------------------------------------------------------------ scale factors
    def getSF_vsjet(self, tau, syst="nom"):
        """VSjet SF only (product over the taus of each event): used for the component
        variations, whose syst keys the VSe/VSmu corrections do not know."""
        ntaus = ak.num(tau)
        taus = ak.flatten(tau)
        values = {"pt": np.array(taus.pt), "dm": np.array(taus.decayMode), "genmatch": np.array(taus.genPartFlav),
                  "wp": self.vsjet_wp, "wp_VSe": self.vse_wp, "wp_VSmu": self.vsmu_wp, "syst": syst, "flag": "dm"}
        return self._per_event_product(_evaluate(self.corr_vsjet, values), ntaus)

    def getSF(self, tau, syst="nom"):
        """Per-event (VSjet, VSe, VSmu) SFs, each the product over the taus of the event."""
        ntaus = ak.num(tau)
        taus = ak.flatten(tau)
        pt, eta = np.array(taus.pt), np.array(taus.eta)
        dm, genmatch = np.array(taus.decayMode), np.array(taus.genPartFlav)

        # flag "dm": pt-parametrised and binned in decay mode ("pt" alone also possible)
        vsjet = {"pt": pt, "dm": dm, "genmatch": genmatch, "wp": self.vsjet_wp,
                 "wp_VSe": self.vse_wp, "wp_VSmu": self.vsmu_wp, "syst": syst, "flag": "dm"}
        vse = {"eta": eta, "dm": dm, "genmatch": genmatch, "wp": self.vse_wp, "syst": syst}
        vsmu = {"eta": eta, "genmatch": genmatch, "wp": self.vsmu_wp,
                "wp_VSjet": self._vsmu_wp_vsjet(), "wp_VSe": self.vse_wp, "syst": syst}

        sf_vsjet = self._per_event_product(_evaluate(self.corr_vsjet, vsjet), ntaus)
        sf_vse = self._per_event_product(_evaluate(self.corr_vse, vse), ntaus)
        sf_vsmu = self._per_event_product(_evaluate(self.corr_vsmu, vsmu), ntaus)
        return sf_vsjet, sf_vse, sf_vsmu

    def append_tauID_sf(self, taus: ak.Array, weights: Weights):
        """Single-WP tau ID SFs (WP = self.vsjet_wp)."""
        sf_vsjet_nom, sf_vse_nom, sf_vsmu_nom = self.getSF(taus, syst="nom")
        sf_vsjet_up, sf_vse_up, sf_vsmu_up = self.getSF(taus, syst="up")
        sf_vsjet_down, sf_vse_down, sf_vsmu_down = self.getSF(taus, syst="down")

        if self.vsjet_components:
            weights.add('tauIDvsjet_sf', sf_vsjet_nom)
            self._add_vsjet_components(weights, sf_vsjet_nom, [(self.vsjet_wp, taus, None)])
        else:
            weights.add('tauIDvsjet_sf', sf_vsjet_nom, sf_vsjet_up, sf_vsjet_down)
        weights.add('tauIDvse_sf', sf_vse_nom, sf_vse_up, sf_vse_down)
        weights.add('tauIDvsmu_sf', sf_vsmu_nom, sf_vsmu_up, sf_vsmu_down)

        return (sf_vsjet_nom, sf_vsjet_up, sf_vsjet_down, sf_vse_nom, sf_vse_up, sf_vse_down,
                sf_vsmu_nom, sf_vsmu_up, sf_vsmu_down)

    def append_tauID_multiwp_sf(self,
                                taus_vtight: ak.Array, taus_tight: ak.Array, taus_loose: ak.Array,
                                mask_vtight: ak.Array, mask_tight: ak.Array, mask_loose: ak.Array,
                                weights: Weights,
                                variations=True):
        """Tau ID SFs for events whose leading tau passes VTight, else Tight, else Loose
        (masks in that priority order, Loose the fallback)."""
        wp_sets = [("VTight", taus_vtight), ("Tight", taus_tight), ("Loose", taus_loose)]
        systs = ("nom", "up", "down") if variations else ("nom",)

        original_wp = self.vsjet_wp          # restored below: no state change for the caller
        sf = {}                              # sf[syst] = [(vsjet, vse, vsmu) per WP in wp_sets order]
        for syst in systs:
            sf[syst] = []
            for wp, taus in wp_sets:
                self.vsjet_wp = wp
                sf[syst].append(self.getSF(taus, syst=syst))
        self.vsjet_wp = original_wp

        def pick(syst, k):
            """k = 0 (VSjet), 1 (VSe), 2 (VSmu): the SF of the WP selected by the masks."""
            (vt, t, lo) = (sf[syst][i][k] for i in range(3))
            return ak.where(mask_vtight, vt, ak.where(mask_tight, t, lo))

        sf_vsjet_nom, sf_vse_nom, sf_vsmu_nom = (pick("nom", k) for k in range(3))

        if not variations:
            weights.add('tauIDvsjet_sf', sf_vsjet_nom)
            weights.add('tauIDvse_sf', sf_vse_nom)
            weights.add('tauIDvsmu_sf', sf_vsmu_nom)
            return sf_vsjet_nom, None, None, sf_vse_nom, None, None, sf_vsmu_nom, None, None

        sf_vsjet_up, sf_vse_up, sf_vsmu_up = (pick("up", k) for k in range(3))
        sf_vsjet_dn, sf_vse_dn, sf_vsmu_dn = (pick("down", k) for k in range(3))

        if self.vsjet_components:
            # Run 2 v15: the total up/down equal the nominal -> nominal SF without a variation,
            # plus one variation per uncertainty component (ratio to the nominal SF)
            weights.add('tauIDvsjet_sf', sf_vsjet_nom)
            self._add_vsjet_components(
                weights, sf_vsjet_nom,
                [("VTight", taus_vtight, mask_vtight), ("Tight", taus_tight, mask_tight),
                 ("Loose", taus_loose, mask_loose)])
        else:
            weights.add('tauIDvsjet_sf', sf_vsjet_nom, sf_vsjet_up, sf_vsjet_dn)
        weights.add('tauIDvse_sf', sf_vse_nom, sf_vse_up, sf_vse_dn)
        weights.add('tauIDvsmu_sf', sf_vsmu_nom, sf_vsmu_up, sf_vsmu_dn)

        return (sf_vsjet_nom, sf_vsjet_up, sf_vsjet_dn, sf_vse_nom, sf_vse_up, sf_vse_dn,
                sf_vsmu_nom, sf_vsmu_up, sf_vsmu_dn)

    def _add_vsjet_components(self, weights, sf_nom, wp_taus_masks):
        """Weights tauIDvsjet_<component>: per-event VSjet SF with that component shifted,
        divided by the nominal VSjet SF (the nominal is applied once via tauIDvsjet_sf).
        wp_taus_masks: [(wp, taus, mask)] in priority order; the first mask that is true
        selects the WP, the last entry is the fallback (same logic as the nominal)."""
        original_wp = self.vsjet_wp
        nom = ak.where(sf_nom == 0, 1.0, sf_nom)
        ones = ak.ones_like(nom)
        for comp in self.vsjet_components:
            shifted = {}
            for direction in ("up", "down"):
                per_wp = []
                for wp, taus, _ in wp_taus_masks:
                    self.vsjet_wp = wp
                    per_wp.append(self.getSF_vsjet(taus, syst=f"{comp}_{direction}"))
                sel = per_wp[-1]
                for (_, _, mask), val in zip(reversed(wp_taus_masks[:-1]), reversed(per_wp[:-1])):
                    sel = ak.where(mask, val, sel)
                shifted[direction] = ak.where(sf_nom == 0, 1.0, sel / nom)
            weights.add(f"tauIDvsjet_{comp}", ones, shifted["up"], shifted["down"])
        self.vsjet_wp = original_wp

    # ------------------------------------------------------------------ energy scale
    def tau_energy_scale_correction(self, tau):
        """Legacy TES helper (used by tests/test_leptonsSF.py); the processors use the
        module-level tau_energy_scale(). Returns the corrected pt and mass, nominal / up / down;
        decay modes 5 and 6 are left unscaled."""
        counts = ak.num(tau)
        flat = ak.flatten(tau)
        valid = (flat.decayMode != 5) & (flat.decayMode != 6)
        masked = ak.mask(flat, valid)
        values = {"pt": masked.pt, "eta": masked.eta, "dm": masked.decayMode, "genmatch": masked.genPartFlav,
                  "id": self.tagger, "wp": self.vsjet_wp, "wp_VSe": self.vse_wp}

        def scale(syst):
            return ak.unflatten(ak.fill_none(_evaluate(self.corr_enscale, {**values, "syst": syst}), 1.0), counts)

        es_nom, es_up, es_down = scale("nom"), scale("up"), scale("down")
        tau_pt, tau_mass = es_nom * tau.pt, es_nom * tau.mass
        # up/down are applied on top of the nominal-corrected values (as before)
        return tau_pt, es_up * tau_pt, es_down * tau_pt, tau_mass, es_up * tau_mass, es_down * tau_mass


def tau_energy_scale(sink, events, tagger, wp_VSjet, wp_VSe, unc_type=None, is_correction=True,
                     dm2IndexErrorWorkaround=False, clibhandler=None):
    """Tau energy scale, compatible with the coffea systematics interface.
    is_correction=True : apply the nominal TES to events.Tau (keeps pt_nanoaod / mass_nanoaod)
    is_correction=False: return the up/down shifted (pt, mass), unc_type must be "Scale".
    Decay modes 5 and 6 (and 2 with dm2IndexErrorWorkaround, for files without DM 2) are left unscaled."""
    # FIXME: one WP (wp_VSjet) for all taus; the multi-WP selection uses Tight / Loose taus as well
    if clibhandler is None:
        raise ValueError("clibhandler required for tau_energy_scale function")
    corr_enscale = clibhandler.getCorrectionSet("tau")["tau_energy_scale"]

    counts = ak.num(events.Tau.pt)
    taus = ak.flatten(events.Tau)

    valid = (taus.decayMode != 5) & (taus.decayMode != 6)
    if dm2IndexErrorWorkaround:
        valid = valid & (taus.decayMode != 2)
    masked = ak.mask(taus, valid, valid_when=True)
    values = {"pt": masked.pt, "eta": masked.eta, "mass": masked.mass, "dm": masked.decayMode,
              "genmatch": masked.genPartFlav, "wp": wp_VSjet, "wp_VSe": wp_VSe, "id": tagger}

    def scale(syst):
        return ak.fill_none(_evaluate(corr_enscale, {**values, "syst": syst}), 1.0)

    if is_correction:
        taus["pt_nanoaod"] = taus.pt
        taus["mass_nanoaod"] = taus.mass
        es_nom = scale("nom")
        taus["pt"] = es_nom * taus.pt_nanoaod
        taus["mass"] = es_nom * taus.mass_nanoaod
        events["Tau"] = ak.unflatten(taus, counts)
        return events

    if not hasattr(events, "genWeight"):
        raise ValueError("Scale uncertainties should only be applied to MC!")
    if unc_type != "Scale":
        raise ValueError(f"unc_type must be Scale, got {unc_type}")
    if not hasattr(taus, "pt_nanoaod"):
        raise ValueError("Tau collection missing pt_nanoaod field from applying is_correction of tau_energy_scale")
    es_up, es_down = scale("up"), scale("down")
    # coffea unflattens and sets these as the pt / mass of the up / down variations
    return ak.zip({
        "pt": np.concatenate(((es_up * taus.pt_nanoaod)[:, None], (es_down * taus.pt_nanoaod)[:, None]), axis=1),
        "mass": np.concatenate(((es_up * taus.mass_nanoaod)[:, None], (es_down * taus.mass_nanoaod)[:, None]), axis=1),
    }, depth_limit=1)
