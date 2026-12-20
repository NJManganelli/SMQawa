import awkward as ak
import numpy as np
import hist
from coffea.nanoevents.methods import candidate
from coffea.analysis_tools import Weights, PackedSelection
from coffea.util import coffea_console

from qawa.common import trigger_rules, transverse_energy, theory_ps_weight, theory_pdf_weight
from qawa.process.wztau2lnu_inclusive import (
    wzinclusive_processor as _InclusiveProcessor,
    build_leptons,
    build_leptons_fv,
    build_leptons_fv_loose,
    build_htaus,
    build_htaus_fv,
    build_jets,
)


def _h1(name, nbins, lo, hi, label):
    return hist.Hist(
        hist.axis.StrCategory([], name="channel", growth=True),
        hist.axis.StrCategory([], name="systematic", growth=True),
        hist.axis.Regular(nbins, lo, hi, name=name, label=label),
        hist.storage.Weight(),
    )


def _h2(xname, yname, nbins, lo, hi, xlabel, ylabel):
    return hist.Hist(
        hist.axis.StrCategory([], name="channel", growth=True),
        hist.axis.StrCategory([], name="systematic", growth=True),
        hist.axis.Regular(nbins, lo, hi, name=xname, label=xlabel),
        hist.axis.Regular(nbins, lo, hi, name=yname, label=ylabel),
        hist.storage.Weight(),
    )


def build_fxsec_histos():
    return {
        # truth vs reco
        'met_pt_fv_vs_reco': _h2("met_pt_fv", "met_pt", 100, 0, 800, r"$p_{T}^{miss}$ (GeV, truth)", r"$p_{T}^{miss}$ (GeV, reco)"),
        'tau_pt_fv_vs_reco': _h2("tau_pt_fv", "tau_pt", 100, 0, 800, r"$p_{T}^{\tau}$ (GeV, truth)", r"$p_{T}^{\tau}$ (GeV, reco)"),
        'dilep_pt_fv_vs_reco': _h2("dilep_pt_fv", "dilep_pt", 60, 0, 600, r"$p_{T}^{\ell\ell}$ (GeV, truth)", r"$p_{T}^{\ell\ell}$ (GeV, reco)"),
        'dilep_m_fv_vs_reco': _h2("dilep_m_fv", "dilep_m", 60, 0, 120, r"$M_{\ell\ell}$ (GeV, truth)", r"$M_{\ell\ell}$ (GeV, reco)"),
        'dilep_tau_met_hadron_mt_fv_vs_reco': _h2("dilep_tau_met_hadron_mt_fv", "dilep_tau_met_hadron_mt", 150, 0, 1500,
                                                  r"$M_{T}^{WZ}$ (GeV, truth)", r"$M_{T}^{WZ}$ (GeV, reco)"),
        # 1D reco / truth
        'dilep_pt': _h1("dilep_pt", 60, 0, 600, r"$p_{T}^{\ell\ell}$ (GeV, reco)"),
        'dilep_pt_fv': _h1("dilep_pt_fv", 60, 0, 600, r"$p_{T}^{\ell\ell}$ (GeV, truth)"),
        'dilep_m': _h1("dilep_m", 60, 0, 120, r"$M_{\ell\ell}$ (GeV, reco)"),
        'dilep_m_fv': _h1("dilep_m_fv", 60, 0, 120, r"$M_{\ell\ell}$ (GeV, truth)"),
        'met_pt': _h1("met_pt", 100, 0, 1000, r"$p_{T}^{miss}$ (GeV, reco)"),
        'met_pt_fv': _h1("met_pt_fv", 100, 0, 1000, r"$p_{T}^{miss}$ (GeV, truth)"),
        'met_phi': _h1("met_phi", 50, -np.pi, np.pi, r"$\phi^{miss}$"),
        'met_uncertainty': _h1("met_uncertainty", 50, 0, 100, r"$p_{T}^{miss}$ uncertainty (GeV)"),
        'tau_pt': _h1("tau_pt", 60, 0, 600, r"$p_{T}^{\tau}$ (GeV, reco)"),
        'tau_pt_fv': _h1("tau_pt_fv", 60, 0, 600, r"$p_{T}^{\tau}$ (GeV, truth)"),
        'dilep_tau_met_hadron_mt': _h1("dilep_tau_met_hadron_mt", 150, 0, 1500, r"$M_{T}^{WZ}$ (GeV, reco)"),
        'dilep_tau_met_hadron_mt_fv': _h1("dilep_tau_met_hadron_mt_fv", 150, 0, 1500, r"$M_{T}^{WZ}$ (GeV, truth)"),
        'njets': _h1("njets", 5, 0, 5, r"$N_{jet}$ ($p_{T}>30$ GeV)"),
        'ngood_jets_fv': _h1("ngood_jets_fv", 5, 0, 5, r"$N_{jet}$ ($p_{T}>30$ GeV, truth)"),
        'dphi_met_ll': _h1("dphi_met_ll", 50, 0, np.pi, r"$\Delta \phi(\ell\ell,p_{T}^{miss})$"),
        'leading_lep_pt': _h1("leading_lep_pt", 50, 30, 530, r"$p_T^{\ell_1}$ (GeV)"),
        'trailing_lep_pt': _h1("trailing_lep_pt", 50, 30, 530, r"$p_T^{\ell_2}$ (GeV)"),
        'leading_lep_pt_fv': _h1("leading_lep_pt_fv", 50, 30, 530, r"$p_T^{\ell_1}$ (GeV, truth)"),
        'trailing_lep_pt_fv': _h1("trailing_lep_pt_fv", 50, 30, 530, r"$p_T^{\ell_2}$ (GeV, truth)"),
        'leading_lep_eta': _h1("leading_lep_eta", 50, -5, 5, r"$\eta(\ell_1)$"),
        'trailing_lep_eta': _h1("trailing_lep_eta", 50, -5, 5, r"$\eta(\ell_2)$"),
        'leading_lep_phi': _h1("leading_lep_phi", 50, -np.pi, np.pi, r"$\phi(\ell_1)$"),
        'trailing_lep_phi': _h1("trailing_lep_phi", 50, -np.pi, np.pi, r"$\phi(\ell_2)$"),
    }


FILL_1D = (
    'met_pt', 'met_pt_fv', 'njets', 'ngood_jets_fv',
    'dilep_m', 'dilep_m_fv', 'dilep_pt', 'dilep_pt_fv',
    'tau_pt', 'tau_pt_fv',
    'dilep_tau_met_hadron_mt', 'dilep_tau_met_hadron_mt_fv',
)
FILL_1D_NOMINAL_ONLY = (
    'met_phi', 'met_uncertainty', 'dphi_met_ll',
    'leading_lep_pt', 'trailing_lep_pt', 'leading_lep_pt_fv', 'trailing_lep_pt_fv',
    'leading_lep_eta', 'trailing_lep_eta', 'leading_lep_phi', 'trailing_lep_phi',
)
FILL_2D = (
    ('met_pt_fv', 'met_pt', 'met_pt_fv_vs_reco'),
    ('tau_pt_fv', 'tau_pt', 'tau_pt_fv_vs_reco'),
    ('dilep_pt_fv', 'dilep_pt', 'dilep_pt_fv_vs_reco'),
    ('dilep_m_fv', 'dilep_m', 'dilep_m_fv_vs_reco'),
    ('dilep_tau_met_hadron_mt_fv', 'dilep_tau_met_hadron_mt', 'dilep_tau_met_hadron_mt_fv_vs_reco'),
)


class wzinclusive_processor(_InclusiveProcessor):
    """Same constructor arguments as brewer-remote-inclusive.py passes for 'inc-WZ-Fxsec'."""

    def __init__(self, era: str = '2018', ewk_process_name=None, run_period: str = '', version="v9"):
        super().__init__(era=era, ewk_process_name=ewk_process_name, run_period=run_period,
                         split_by_charge=False, split_FV=False, pol=False, version=version)
        self.build_histos = build_fxsec_histos

    def process_shift(self, event, shift_name: str = ''):
        dataset = event.metadata['dataset']
        if event.metadata.get("is_data"):
            raise ValueError("The Fxsec processor needs generator information: run it on signal MC only")
        selection = PackedSelection(dtype="uint64")
        weights = Weights(len(event), storeIndividual=True)
        variations = shift_name is None
        histos = self.build_histos()
        out = {}

        # ── event filters (same as the inclusive processor) ──────────────────
        selection.add('lumimask', np.ones(len(event), dtype='bool'))
        selection.add('triggers', trigger_rules(event, self._triggers, self._era, True))
        if self._jetveto is not None:
            # veto on ALL jets in the flagged eta-phi cells (Run 2 maps; for 2018 includes the HEM 15/16 box)
            selection.add('jetveto', ~ak.any(
                self._jetveto.evaluate('jetvetomap', event.OrigJet.eta, event.OrigJet.phi), axis=1))
        selection.add(
            'metfilter',
            event.Flag.globalSuperTightHalo2016Filter &
            event.Flag.HBHENoiseFilter &
            event.Flag.HBHENoiseIsoFilter &
            event.Flag.EcalDeadCellTriggerPrimitiveFilter &
            event.Flag.goodVertices &
            event.Flag.eeBadScFilter &
            event.Flag.globalTightHalo2016Filter &
            event.Flag.BadChargedCandidateFilter &
            event.Flag.BadPFMuonFilter
        )
        pv = event.PV
        selection.add('goodPV', (pv.ndof > 4) & (np.abs(pv.z) < 24.0) & (np.sqrt(pv.x**2 + pv.y**2) < 2.0))

        # ── truth (fiducial volume) ──────────────────────────────────────────
        gen_leptons = event.GenDressedLepton
        gen_leptons["charge"] = ak.where(gen_leptons.pdgId < 0, 1, -1)
        gen_muons = gen_leptons[abs(gen_leptons.pdgId) == 13]
        gen_electrons = gen_leptons[abs(gen_leptons.pdgId) == 11]
        tight_lep_fv = build_leptons_fv(gen_muons, gen_electrons)
        loose_lep_fv = build_leptons_fv_loose(gen_muons, gen_electrons)
        ntight_lep_fv = ak.num(tight_lep_fv)
        nloose_lep_fv = ak.num(loose_lep_fv)

        tight_tau_fv = build_htaus_fv(event.GenVisTau, nanoAODversion=self._ver)
        lead_tau_fv = ak.firsts(tight_tau_fv)
        ntight_tau_fv = ak.num(tight_tau_fv)

        pairs_fv = ak.combinations(tight_lep_fv, 2, axis=1, fields=['l1', 'l2'])
        pairs_fv_ossf = pairs_fv[ak.fill_none((pairs_fv.l1.pdgId + pairs_fv.l2.pdgId) == 0, False)]
        mass_fv = (pairs_fv_ossf.l1 + pairs_fv_ossf.l2).mass
        pairs_fv_best = pairs_fv_ossf[ak.argmin(np.abs(mass_fv - self.zmass), axis=1, keepdims=True)]
        lead_lep_fv = ak.firsts(pairs_fv_best.l1)
        subl_lep_fv = ak.firsts(pairs_fv_best.l2)
        dilep_p4_fv = lead_lep_fv + subl_lep_fv

        p4_met_fv = ak.zip(
            {"pt": event.GenMET.pt, "eta": ak.zeros_like(event.GenMET.pt), "phi": event.GenMET.phi,
             "mass": ak.zeros_like(event.GenMET.pt), "charge": ak.zeros_like(event.GenMET.pt)},
            with_name="PtEtaPhiMCandidate", behavior=candidate.behavior,
        )

        genjets = event.GenJet
        jet_mask_fv = (
            ~ak.any(genjets.metric_table(tight_lep_fv) <= 0.4, axis=2) &
            ~ak.any(genjets.metric_table(tight_tau_fv) <= 0.4, axis=2) &
            (genjets.pt > 30.0) & (np.abs(genjets.eta) < 4.7)
        )
        good_jets_fv = genjets[jet_mask_fv]
        ngood_jets_fv = ak.num(good_jets_fv)

        dilep_tau_met_p4_fv = dilep_p4_fv + lead_tau_fv + p4_met_fv
        dilep_tau_met_hadron_mt_fv = np.sqrt(
            (transverse_energy(lead_lep_fv) + transverse_energy(subl_lep_fv) + transverse_energy(lead_tau_fv) + p4_met_fv.pt) ** 2
            - dilep_tau_met_p4_fv.pt ** 2)

        # ── reco objects (identical to the inclusive processor) ──────────────
        muonSFs = self._leSF.muonSF(event.Muon, variations=variations)
        elecSFs = self._leSF.electronSF(event.Electron, variations=variations)
        muons = event.Muon
        for k, v in muonSFs.items():
            muons = ak.with_field(muons, v, k)
        electrons = event.Electron
        for k, v in elecSFs.items():
            electrons = ak.with_field(electrons, v, k)
        tight_lep, loose_lep, _ = build_leptons(
            muons, electrons, nanoAODversion=self._ver, analysisID="inc-WZ-baseline",
            leptonIDs={"electronID": self.electronID, "muonID": self.muonID, "muonISO": self.muonISO},
        )
        tight_lep = tight_lep[ak.argsort(tight_lep.pt, axis=1, ascending=False)]
        ntight_lep = ak.num(tight_lep)
        nloose_lep = ak.num(loose_lep)

        taus_by_wp = build_htaus(event.Tau, tight_lep, nanoAODversion=self._ver, tauIDvsj_wps=("VTight", "Tight", "Loose"),
                                 tauIDvse_wp=self.tauIDvse_wp, tauIDvsmu_wp=self.tauIDvsmu_wp)
        had_taus = taus_by_wp["VTight"][ak.argsort(taus_by_wp["VTight"].pt, axis=1, ascending=False)]
        had_taus_tight = taus_by_wp["Tight"][ak.argsort(taus_by_wp["Tight"].pt, axis=1, ascending=False)]
        had_taus_loose = taus_by_wp["Loose"][ak.argsort(taus_by_wp["Loose"].pt, axis=1, ascending=False)]
        nhtaus_vtight = ak.num(had_taus)
        nhtaus_tight = ak.num(had_taus_tight)
        tau_mask_vtight = nhtaus_vtight >= 1
        tau_mask_tight = nhtaus_tight >= 1
        tau_mask_loose = ak.num(had_taus_loose) >= 1
        lead_tau = ak.firsts(had_taus)          # the signal region requires exactly one very tight tau

        good_jets, _ = build_jets(event.Jet, tight_lep, had_taus_loose, self.btag_wp, self._btag,
                                  nanoAODversion=self._ver, era=self._era)
        ngood_jets = ak.num(good_jets)

        pair = ak.combinations(tight_lep, 2, axis=1, fields=['l1', 'l2'])
        mass = (pair.l1 + pair.l2).mass
        z_cand = ak.local_index(mass, axis=1) == ak.argmin(np.abs(mass - self.zmass), axis=1)
        dilep = pair[z_cand]
        extra_lep = tight_lep[
            ~ak.any(tight_lep.metric_table(dilep.l1) <= 0.01, axis=2) &
            ~ak.any(tight_lep.metric_table(dilep.l2) <= 0.01, axis=2)
        ]
        lead_lep = ak.firsts(dilep.l1)
        subl_lep = ak.firsts(dilep.l2)
        dilep_p4 = lead_lep + subl_lep
        dilep_m = dilep_p4.mass
        dilep_pt = dilep_p4.pt

        p4_met = ak.zip(
            {"pt": event.MET.pt, "eta": ak.zeros_like(event.MET.pt), "phi": event.MET.phi,
             "mass": ak.zeros_like(event.MET.pt), "charge": ak.zeros_like(event.MET.pt)},
            with_name="PtEtaPhiMCandidate", behavior=candidate.behavior,
        )
        emu_met = ak.firsts(extra_lep, axis=1) + p4_met
        reco_met_pt = ak.where(ntight_lep == 2, p4_met.pt, emu_met.pt)
        reco_met_phi = ak.where(ntight_lep == 2, p4_met.phi, emu_met.phi)
        met_px = reco_met_pt * np.cos(reco_met_phi)
        met_py = reco_met_pt * np.sin(reco_met_phi)
        ptmiss_unc = np.sqrt((met_px**2 * event.MET.covXX + 2 * met_px * met_py * event.MET.covXY
                              + met_py**2 * event.MET.covYY) / (reco_met_pt**2))
        dilep_dphi_met = ak.where(ntight_lep == 2, dilep_p4.delta_phi(p4_met), dilep_p4.delta_phi(emu_met))

        dilep_tau_met_p4 = dilep_p4 + lead_tau + p4_met
        dilep_tau_met_hadron_mt = np.sqrt(
            (transverse_energy(lead_lep) + transverse_energy(subl_lep) + transverse_energy(lead_tau) + p4_met.pt) ** 2
            - dilep_tau_met_p4.pt ** 2)

        # ── selection bits ───────────────────────────────────────────────────
        selection.add("require-ossf", (ntight_lep == 2) & (nloose_lep == 0) & (ak.firsts(tight_lep).pt > 25) &
                      ak.fill_none((lead_lep.pdgId + subl_lep.pdgId) == 0, False))
        selection.add("require-2lep", (ntight_lep == 2) & (nloose_lep == 0) & (ak.firsts(tight_lep).pt > 25))
        selection.add('high_met_pt', ak.fill_none(reco_met_pt > 30, False))
        selection.add('dilep_m', ak.fill_none(np.abs(dilep_m - self.zmass) < 15, False))
        selection.add('dilep_pt', ak.fill_none(dilep_pt > 30, False))
        selection.add('dilep_dphi_met', ak.fill_none(np.abs(dilep_dphi_met) > 1.0, False))
        selection.add('0njets', ngood_jets == 0)
        selection.add('1njets', ngood_jets <= 1)
        selection.add('1njets_only', ngood_jets == 1)
        selection.add('1nhtaus_vtight', nhtaus_vtight == 1)
        selection.add('2plusnhtaus_tight', nhtaus_tight >= 2)

        selection.add("require-ossf-fv", (ntight_lep_fv == 2) & (nloose_lep_fv == 0) & (ak.firsts(tight_lep_fv).pt > 25) &
                      ak.fill_none((lead_lep_fv.pdgId + subl_lep_fv.pdgId) == 0, False))
        selection.add("require-2lep_fv", (ntight_lep_fv == 2) & (nloose_lep_fv == 0) & (ak.firsts(tight_lep_fv).pt > 25))
        selection.add('fv_mll', ak.fill_none(np.abs(dilep_p4_fv.mass - self.zmass) < 15, False))
        selection.add('fv_ptll', ak.fill_none(dilep_p4_fv.pt > 30, False))
        selection.add('fv_high_met', ak.fill_none(p4_met_fv.pt > 30, False))   # not part of the FV definition
        selection.add('1nhtaus_fv', ntight_tau_fv == 1)
        selection.add('0nfvjets', ngood_jets_fv == 0)
        selection.add('1nfvjets', ngood_jets_fv <= 1)
        selection.add('1nfvjets_only', ngood_jets_fv == 1)

        # ── weights (MC part of the inclusive processor) ─────────────────────
        _ones = np.ones(len(event))
        weights.add('genweight', event.genWeight)
        if self._jpSF is not None:
            self._jpSF.append_jetPU_sf(good_jets, weights, variations=variations)
        self._purw.append_pileup_weight(weights, event.Pileup.nTrueInt, variations=variations)
        self._tauID.append_tauID_multiwp_sf(had_taus, had_taus_tight, had_taus_loose,
                                            tau_mask_vtight, tau_mask_tight, tau_mask_loose,
                                            weights, variations=variations)
        self._add_trigger_sf(weights, lead_lep, subl_lep, clibhandler=self.clibhandler, variations=variations)
        self._leSF.append_lepton_sf(lead_lep, subl_lep, weights, variations=variations)
        if self.ewk_process_name:
            self.ewk_corr.get_weight(event.GenPart, event.Generator.x1, event.Generator.x2, weights)
        elif variations:
            weights.add("kEW", _ones, _ones, _ones)
        if variations:
            theory_ps_weight(weights, event.PSWeight if "PSWeight" in event.fields else None)
            theory_pdf_weight(weights, event.LHEPdfWeight if "LHEPdfWeight" in event.fields else None)
            if ('LHEScaleWeight' in event.fields) and (len(event.LHEScaleWeight[0]) > 0):
                n_scale = len(event.LHEScaleWeight[0])
                idx = {9: ((1, 7), (3, 5), (0, 8)), 8: ((1, 6), (3, 4), (0, 7)), 18: ((2, 14), (6, 10), (0, 16))}.get(n_scale)
                if idx is None:
                    if self._process_shift_warnings:
                        coffea_console.print("WARNING: QCD scale variation type not recognised ... ")
                else:
                    for i, (up, dn) in enumerate(idx):
                        weights.add(f'QCDScale{i}w', _ones, event.LHEScaleWeight[:, up], event.LHEScaleWeight[:, dn])
        if 'L1PreFiringWeight' in event.fields:
            weights.add("prefiring_weight", event.L1PreFiringWeight.Nom, event.L1PreFiringWeight.Dn, event.L1PreFiringWeight.Up)

        # ── channels ─────────────────────────────────────────────────────────
        common_sel = ['triggers', 'lumimask', 'goodPV', 'metfilter'] + (["jetveto"] if "jetveto" in selection.names else [])
        reco_base = common_sel + ['require-ossf', 'require-2lep', 'dilep_m', 'dilep_dphi_met', 'dilep_pt', '1nhtaus_vtight', 'high_met_pt']
        truth_base = ['require-ossf-fv', 'require-2lep_fv', '1nhtaus_fv', 'fv_mll', 'fv_ptll']
        reco = {   # inclusive inc-SR0 / inc-SR1 / inc-SR01
            "0": reco_base + ['0njets', '~2plusnhtaus_tight'],
            "1": reco_base + ['1njets_only'],
            "01": reco_base + ['1njets', '~2plusnhtaus_tight'],
        }
        truth = {"0": truth_base + ['0nfvjets'], "1": truth_base + ['1nfvjets_only'], "01": truth_base + ['1nfvjets']}

        def _require(bits):
            return selection.require(**{b.lstrip('~'): not b.startswith('~') for b in bits})

        channels = {}
        for tag in ("0", "1", "01"):
            pass_reco, pass_truth = _require(reco[tag]), _require(truth[tag])
            channels.update({
                f"both-SR{tag}": pass_reco & pass_truth,
                f"truth-only{tag}": ~pass_reco & pass_truth,
                f"reco-only{tag}": pass_reco & ~pass_truth,
                f"none{tag}": ~pass_reco & ~pass_truth,
                f"reco{tag}": pass_reco,
                f"truth{tag}": pass_truth,
            })

        # ── variables ────────────────────────────────────────────────────────
        out['met_pt'] = reco_met_pt
        out['met_phi'] = reco_met_phi
        out['met_uncertainty'] = ptmiss_unc
        out['met_pt_fv'] = p4_met_fv.pt
        out['njets'] = ngood_jets
        out['ngood_jets_fv'] = ngood_jets_fv
        out['dilep_m'] = dilep_m
        out['dilep_m_fv'] = dilep_p4_fv.mass
        out['dilep_pt'] = dilep_pt
        out['dilep_pt_fv'] = dilep_p4_fv.pt
        out['dphi_met_ll'] = np.abs(dilep_dphi_met)
        out['tau_pt'] = lead_tau.pt
        out['tau_pt_fv'] = lead_tau_fv.pt
        out['dilep_tau_met_hadron_mt'] = dilep_tau_met_hadron_mt
        out['dilep_tau_met_hadron_mt_fv'] = dilep_tau_met_hadron_mt_fv
        out['leading_lep_pt'] = lead_lep.pt
        out['trailing_lep_pt'] = subl_lep.pt
        out['leading_lep_eta'] = lead_lep.eta
        out['trailing_lep_eta'] = subl_lep.eta
        out['leading_lep_phi'] = lead_lep.phi
        out['trailing_lep_phi'] = subl_lep.phi
        out['leading_lep_pt_fv'] = lead_lep_fv.pt
        out['trailing_lep_pt_fv'] = subl_lep_fv.pt
        out = {k: ak.to_numpy(ak.fill_none(v, -99)) for k, v in out.items()}

        def _weight(cut, syst):
            w = weights.weight(modifier=syst) if (syst is not None and syst in weights.variations) else weights.weight()
            return np.nan_to_num(np.asarray(w)[cut], nan=1.0, posinf=1.0, neginf=1.0)

        systematics = ([None] + list(weights.variations)) if variations else [shift_name]
        for ch, cut in channels.items():
            cut = np.asarray(cut)
            for syst in systematics:
                systname = 'nominal' if syst is None else syst
                w = _weight(cut, syst)
                for var in FILL_1D:
                    histos[var].fill(channel=ch, systematic=systname, **{var: out[var][cut]}, weight=w)
            if variations:   # nominal-only histograms, filled once per channel
                w = _weight(cut, None)
                for var in FILL_1D_NOMINAL_ONLY:
                    histos[var].fill(channel=ch, systematic='nominal', **{var: out[var][cut]}, weight=w)
                for xvar, yvar, key in FILL_2D:
                    histos[key].fill(channel=ch, systematic='nominal', **{xvar: out[xvar][cut], yvar: out[yvar][cut]}, weight=w)

        self._process_shift_warnings = False
        return {dataset: histos}
