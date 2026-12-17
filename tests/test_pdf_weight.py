import awkward as ak
import numpy as np
import pytest
from coffea.analysis_tools import Weights

from conftest import DATA, input_path
from qawa.common import PDF_MEMBER_RE, theory_pdf_weight

WZ_FILE, needs_wz_file = input_path(DATA, "WZTo3LNu_TuneCP5_13TeV-amcatnloFXFX-pythia8.root")


def member_weights(nevents, nmembers, seed=1):
    rng = np.random.default_rng(seed)
    members = 1 + 0.05 * rng.standard_normal((nevents, nmembers))
    members[:, 0] = 1 + 0.01 * rng.standard_normal(nevents)
    return members


def build(members, doc):
    weights = Weights(len(members), storeIndividual=True)
    weights.add("genWeight", np.linspace(0.5, 1.5, len(members)))
    pdf_weight = None if doc is None else ak.with_parameter(ak.Array(members.tolist()), "__doc__", doc)
    theory_pdf_weight(weights, pdf_weight)
    return weights


def test_hessian_members_are_ratios_to_member_zero():
    members = member_weights(50, 103)
    weights = build(members, "LHE pdf variation weights (w_var / w_nominal) for LHA IDs 325300 - 325402")
    eigenvectors = {s for s in weights.variations if s.startswith("PDF_eig")}
    assert eigenvectors == {f"PDF_eig{k}{d}" for k in range(1, 101) for d in ("Up", "Down")}
    np.testing.assert_allclose(weights.weight("PDF_eig7Up") / weights.weight(), members[:, 7] / members[:, 0])
    np.testing.assert_allclose(weights.weight("PDF_eig7Down") / weights.weight(), 2 - members[:, 7] / members[:, 0])
    np.testing.assert_allclose(weights.weight(), np.linspace(0.5, 1.5, 50))


def test_alphas_is_the_unscaled_half_difference_of_the_alphas_members():
    members = member_weights(50, 103)
    weights = build(members, "LHA IDs 306000 - 306102")
    shift = 0.5 * (members[:, 102] - members[:, 101]) / members[:, 0]
    np.testing.assert_allclose(weights.weight("aS_weightUp") / weights.weight(), 1 + shift)
    np.testing.assert_allclose(weights.weight("aS_weightDown") / weights.weight(), 1 - shift)
    assert not any(s.startswith(("PDF_eig101", "PDF_eig102")) for s in weights.variations)


def test_replica_set_gets_replica_labels_and_no_alphas_shift():
    members = member_weights(20, 101)
    weights = build(members, "LHA IDs 320900 - 321000")
    assert {s for s in weights.variations if s.startswith("PDF_")} == {f"PDF_rep{k}{d}" for k in range(1, 101) for d in ("Up", "Down")}
    np.testing.assert_allclose(weights.weight("aS_weightUp"), weights.weight())


@pytest.mark.parametrize("doc", [None, "LHE pdf variation weights, no id range"])
def test_sample_without_pdf_weights_has_no_member_variations(doc):
    weights = build(member_weights(10, 3), doc)
    assert sorted(weights.variations) == ["aS_weightDown", "aS_weightUp"]


@pytest.mark.parametrize("label, member", [("PDF_eig1Up", True), ("PDF_rep100Down", True), ("PDF_weightUp", False),
                                           ("aS_weightUp", False), ("PDF_eig7", False)])
def test_member_label_pattern(label, member):
    assert bool(PDF_MEMBER_RE.match(label)) == member


@needs_wz_file
def test_hessian_uncertainty_from_summed_members_is_smaller_than_per_event_quadrature():
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
    events = NanoEventsFactory.from_root({WZ_FILE: "Events"}, schemaclass=NanoAODSchema, mode="eager",
                                         entry_stop=20000).events()
    weights = Weights(len(events), storeIndividual=True)
    weights.add("genWeight", np.asarray(events.genWeight))
    theory_pdf_weight(weights, events.LHEPdfWeight)
    nominal = weights.weight().sum()
    hessian = np.sqrt(sum((weights.weight(f"PDF_eig{k}Up").sum() - nominal) ** 2 for k in range(1, 101))) / nominal
    ratios = ak.to_numpy(events.LHEPdfWeight)[:, 1:101] / ak.to_numpy(events.LHEPdfWeight)[:, :1]
    per_event = (weights.weight() * np.sqrt(np.sum((ratios - 1) ** 2, axis=1))).sum() / nominal
    assert 0 < hessian < 0.02
    assert per_event > 3 * hessian
