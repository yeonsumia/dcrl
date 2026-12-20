from agents.crl import CRLAgent
from agents.dcrl_nstep import DCRLNStepAgent
from agents.gcfbc import GCFBCAgent
from agents.gciql import GCIQLAgent
from agents.n_trl import NStepTRLAgent
from agents.qrl import QRLAgent
from agents.td_n import TDNAgent
from agents.trl import TRLAgent
from agents.trl_nstep import TRLNStepAgent

agents = dict(
    # Ours.
    dcrl_nstep=DCRLNStepAgent,
    # Value-learning baselines used in the error-accumulation study.
    trl_nstep=TRLNStepAgent,
    td_n=TDNAgent,
    # Baselines from the original TRL codebase.
    trl=TRLAgent,
    # TRL with a visual encoder, used for the pixel-based OGBench baseline.
    n_trl=NStepTRLAgent,
    crl=CRLAgent,
    qrl=QRLAgent,
    gciql=GCIQLAgent,
    gcfbc=GCFBCAgent,
)
