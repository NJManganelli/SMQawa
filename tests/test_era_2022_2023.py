"""2022/2023 data-taking: the handler payloads per era and subera, and the processor build for data."""
import os
from pathlib import Path

import pytest
import yaml

from conftest import CVMFS_HEAD, input_path

CVMFS, needs_cvmfs = input_path(CVMFS_HEAD, "cms-griddata.cern.ch")
DATA_PATH = Path(__file__).resolve().parent.parent / "src" / "qawa" / "data"

# era as given to the processor -> (handler subera flags, v12 stand-in tag, Summer24 BTV tag, golden JSON)
ERAS = {
    "2022": (dict(), "Run3-22CDSep23-Summer22-NanoAODv12", "Run3-22CDSep23-Summer24-NanoAODv15",
             "Cert_Collisions2022_355100_362760_Golden"),
    "2022EE": (dict(isEE=True), "Run3-22EFGSep23-Summer22EE-NanoAODv12", "Run3-22EFGSep23-Summer24-NanoAODv15",
               "Cert_Collisions2022_355100_362760_Golden"),
    "2023": (dict(), "Run3-23CSep23-Summer23-NanoAODv12", "Run3-23CSep23-Summer24-NanoAODv15",
             "Cert_Collisions2023_366442_370790_Golden"),
    "2023BPix": (dict(isBPix=True), "Run3-23DSep23-Summer23BPix-NanoAODv12", "Run3-23DSep23-Summer24-NanoAODv15",
                 "Cert_Collisions2023_366442_370790_Golden"),
}
RUN_PERIOD = {"2022": "C", "2022EE": "F", "2023": "C", "2023BPix": "D"}


def handler(era):
    from qawa.jsoncorrections import CorrectionlibHandler
    flags = ERAS[era][0]
    return CorrectionlibHandler(era=era[:4], analysis="inc-WZ", nanoAODversion="v15", cvmfs_head=CVMFS_HEAD, **flags)


@needs_cvmfs
@pytest.mark.parametrize("era", ERAS)
def test_handler_takes_the_era_payloads(era):
    _, standin, btv, golden = ERAS[era]
    h = handler(era)
    for key in ("jet_jerc", "jetid", "jetvetomaps", "electron", "electronSS_EtDependent", "muon_Z",
                "muon_scalesmearing", "tau"):
        assert f"/{standin}/" in str(h.getPath(key)), key
    assert f"/{btv}/" in str(h.getPath("btagging"))
    assert "puWeights" not in h.keys()
    assert {"dddy", "trigger_sf"} <= set(h.keys())
    assert Path(h.getPath(golden)).exists()


@needs_cvmfs
@pytest.mark.parametrize("era", ERAS)
def test_data_processor_builds(era):
    import qawa.process.wztau2lnu_inclusive as wzmod
    proc = wzmod.wzinclusive_processor(era=era, version="v15", run_period=RUN_PERIOD[era])
    assert proc._purw is None
    assert proc._jetveto is not None
    assert proc._jetid.cset is not None
    assert proc._lumimask_path.endswith(f"{ERAS[era][3]}.json")


@needs_cvmfs
@pytest.mark.parametrize("era", ERAS)
def test_mc_is_rejected(era):
    import qawa.process.wztau2lnu_inclusive as wzmod
    with pytest.raises(NotImplementedError, match="pileup"):
        wzmod.wzinclusive_processor(era=era, version="v15")


@pytest.mark.parametrize("year", ["2022", "2023"])
def test_trigger_rules_follow_2024(year):
    with open(os.path.join(DATA_PATH, f"{year}-trigger-rules.yaml")) as f:
        rules = yaml.load(f, Loader=yaml.FullLoader)
    with open(os.path.join(DATA_PATH, "2024-trigger-rules.yaml")) as f:
        rules_2024 = yaml.load(f, Loader=yaml.FullLoader)
    assert {k.replace(year, "2024"): v for k, v in rules.items()} == rules_2024
