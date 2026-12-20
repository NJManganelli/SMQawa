import awkward as ak
import numpy as np
import pytest
from coffea.analysis_tools import Weights

from conftest import DATA, input_path
from qawa.common import PDF_INITIAL_STATES, PDF_MEMBER_RE, pdf_initial_state, theory_pdf_weight

WZ_FILE, needs_wz_file = input_path(DATA, "WZTo3LNu_TuneCP5_13TeV-amcatnloFXFX-pythia8.root")


def member_weights(nevents, nmembers, seed=1):
    rng = np.random.default_rng(seed)
    members = 1 + 0.05 * rng.standard_normal((nevents, nmembers))
    members[:, 0] = 1 + 0.01 * rng.standard_normal(nevents)
    return members


HESSIAN_DOC = "LHE pdf variation weights (w_var / w_nominal) for LHA IDs 325300 - 325402"


def incoming(nevents):
    """Incoming parton ids cycling through qqbar (2, -1), qg (21, 3), gq (-4, 21) and gg."""
    pairs = np.array([(2, -1), (21, 3), (-4, 21), (21, 21)])[np.arange(nevents) % 4]
    return pairs[:, 0], pairs[:, 1]


def make_event(members, doc, ids=None):
    id1, id2 = incoming(len(members)) if ids is None else ids
    fields = {"Generator": ak.zip({"id1": id1, "id2": id2})}
    if doc is not None:
        fields["LHEPdfWeight"] = ak.with_parameter(ak.Array(members.tolist()), "__doc__", doc)
    return ak.zip(fields, depth_limit=1)


def build(members, doc, split_initial_state=False, ids=None):
    weights = Weights(len(members), storeIndividual=True)
    weights.add("genWeight", np.linspace(0.5, 1.5, len(members)))
    theory_pdf_weight(weights, make_event(members, doc, ids), split_initial_state=split_initial_state)
    return weights


def test_hessian_members_are_ratios_to_member_zero():
    members = member_weights(50, 103)
    weights = build(members, HESSIAN_DOC)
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


@pytest.mark.parametrize("label, member", [("PDF_eig1Up", True), ("PDF_rep100Down", True), ("PDF_eig3_qgUp", True),
                                           ("PDF_rep9_qqbarDown", True), ("PDF_eig3_qqUp", False), ("PDF_weightUp", False),
                                           ("aS_weightUp", False), ("PDF_eig7", False)])
def test_member_label_pattern(label, member):
    assert bool(PDF_MEMBER_RE.match(label)) == member


def test_initial_state_counts_incoming_gluons():
    id1, id2 = incoming(8)
    states = pdf_initial_state(make_event(np.ones((8, 1)), None, (id1, id2)))
    assert [PDF_INITIAL_STATES[i] for i in states] == ["qqbar", "qg", "qg", "gg"] * 2


def test_initial_state_refuses_other_partons():
    with pytest.raises(ValueError, match="22"):
        pdf_initial_state(make_event(np.ones((2, 1)), None, (np.array([22, 1]), np.array([-1, 21]))))


def test_split_members_vary_only_their_initial_state():
    members = member_weights(40, 103)
    weights = build(members, HESSIAN_DOC, split_initial_state=True)
    assert {s for s in weights.variations if s.startswith("PDF_")} == {
        f"PDF_eig{k}_{state}{d}" for k in range(1, 101) for state in PDF_INITIAL_STATES for d in ("Up", "Down")}
    states = np.array(PDF_INITIAL_STATES)[pdf_initial_state(make_event(members, HESSIAN_DOC))]
    ratio = members[:, 7] / members[:, 0]
    for state in PDF_INITIAL_STATES:
        np.testing.assert_allclose(weights.weight(f"PDF_eig7_{state}Up") / weights.weight(), np.where(states == state, ratio, 1))
        np.testing.assert_allclose(weights.weight(f"PDF_eig7_{state}Down") / weights.weight(), np.where(states == state, 2 - ratio, 1))


def test_split_shifts_add_up_to_the_unsplit_shift():
    members = member_weights(40, 103)
    split = build(members, HESSIAN_DOC, split_initial_state=True)
    unsplit = build(members, HESSIAN_DOC)
    for k in (1, 50, 100):
        shifts = sum(split.weight(f"PDF_eig{k}_{state}Up") - split.weight() for state in PDF_INITIAL_STATES)
        np.testing.assert_allclose(shifts, unsplit.weight(f"PDF_eig{k}Up") - unsplit.weight())


def test_split_labels_do_not_depend_on_the_states_present():
    members = member_weights(6, 103)
    only_qqbar = (np.full(6, 1), np.full(6, -2))
    weights = build(members, HESSIAN_DOC, split_initial_state=True, ids=only_qqbar)
    assert {f"PDF_eig5_{state}Up" for state in PDF_INITIAL_STATES} <= set(weights.variations)
    np.testing.assert_allclose(weights.weight("PDF_eig5_qgUp"), weights.weight())


@needs_wz_file
def test_hessian_uncertainty_from_summed_members_is_smaller_than_per_event_quadrature():
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
    events = NanoEventsFactory.from_root({WZ_FILE: "Events"}, schemaclass=NanoAODSchema, mode="eager",
                                         entry_stop=20000).events()
    weights = Weights(len(events), storeIndividual=True)
    weights.add("genWeight", np.asarray(events.genWeight))
    theory_pdf_weight(weights, events)
    nominal = weights.weight().sum()
    hessian = np.sqrt(sum((weights.weight(f"PDF_eig{k}Up").sum() - nominal) ** 2 for k in range(1, 101))) / nominal
    ratios = ak.to_numpy(events.LHEPdfWeight)[:, 1:101] / ak.to_numpy(events.LHEPdfWeight)[:, :1]
    per_event = (weights.weight() * np.sqrt(np.sum((ratios - 1) ** 2, axis=1))).sum() / nominal
    assert 0 < hessian < 0.02
    assert per_event > 3 * hessian


@needs_wz_file
def test_initial_states_of_the_wz_sample_match_the_lhe_incoming_partons():
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
    events = NanoEventsFactory.from_root({WZ_FILE: "Events"}, schemaclass=NanoAODSchema, mode="eager",
                                         entry_stop=20000).events()
    lhe_incoming = events.LHEPart.pdgId[events.LHEPart.status == -1]
    lhe_gluons = ak.to_numpy(ak.sum(lhe_incoming == 21, axis=1))
    states = pdf_initial_state(events)
    np.testing.assert_array_equal(states, lhe_gluons)
    assert 0.5 < np.mean(states == 0) < 0.75 and 0.25 < np.mean(states == 1) < 0.45
