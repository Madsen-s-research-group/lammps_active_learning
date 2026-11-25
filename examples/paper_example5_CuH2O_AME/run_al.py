"""Active-learning workflow: rough Cu-water interfaces, ACE committee (run5).

    sampler (LammpsSampler, musica GPU)
      -> uncertainty_select (CommitteeUncertaintySelector, datalab GPU)
      -> selector (ROIExtractor, lugus)
      -> annealer (EmbeddingAnnealer, lugus)
      -> evaluator (VaspD3Evaluator, musica GPU)
      -> trainer (AceModelTrainer, datalab GPU)
"""

import os

# Ensure a writable TMPDIR (Slurm nodes may restrict /tmp).
_tmpdir = os.path.expanduser("~/tmp")
os.makedirs(_tmpdir, exist_ok=True)
os.environ["TMPDIR"] = _tmpdir

from pathlib import Path

from remote_handler import configure_logging
from remote_handler.core.cluster_config import ClusterConfig
from remote_handler.core.file_handler import RemoteFileSystem
from remote_handler.workflows.active_learning_base import Schedule
from remote_handler.workflows.staged_active_learning import (
    InputSource,
    Stage,
    StagedActiveLearningHandler,
)
from remote_handler.workflows.trainers import AceModelTrainer

from lammps_al.embedding.annealer import EmbeddingAnnealer
from lammps_al.embedding.extractor import ROIExtractor
from lammps_al.label.evaluator import VaspD3Evaluator
from lammps_al.run.sampler import LammpsSampler
from lammps_al.select.selector import CommitteeUncertaintySelector

configure_logging()  # timestamped logs (level=INFO -> stdout)

STUB = False

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
calchome = Path(__file__).parent.resolve()
config_dir = calchome / "config"
data_dir = Path("/cellar/nunglert/projects/remote_handler/lammps/data")

os.environ["REMOTE_HANDLER_SLURM_TEMPLATES"] = str(config_dir / "templates")

# LAMMPS type order shared across every stage that touches a LAMMPS box
species = ["Cu", "H", "O"]
masses = [63.546, 1.008, 15.999]

# ---------------------------------------------------------------------------
# Clusters: sampling + DFT on musica's H100 partition, committee-eval +
# training on datalab's GPU partition (ace_gpu_train env there), extraction
# + annealing on lugus (plain lammps_al env, CPU). Loaded from the real
# ClusterConfig JSONs below -- executor defaults to "slurm" (unset in all
# JSONs), so these submit real SLURM jobs once STUB=False above.
# ---------------------------------------------------------------------------

musica_gpu_fs = RemoteFileSystem(
    remote_alias="musica", local_temp_path=_tmpdir
)
musica_gpu_cluster = ClusterConfig.from_file(
    str(config_dir / "templates" / "musica_gpu.json")
)

datalab_gpu_fs = RemoteFileSystem(
    remote_alias="datalab", local_temp_path=_tmpdir
)
datalab_gpu_cluster = ClusterConfig.from_file(
    str(config_dir / "templates" / "datalab.json")
)


# DFT on musica's H100 partition (GPU VASP build) 
musica_vasp_fs = RemoteFileSystem(
    remote_alias="musica", local_temp_path=_tmpdir
)
musica_vasp_cluster = ClusterConfig.from_file(
    str(config_dir / "templates" / "musica_gpu_vasp.json")
)

# Extraction + annealing (see stages 2/3 below):
lugus_fs = RemoteFileSystem(remote_alias="lugus", local_temp_path=_tmpdir)
lugus_cluster = ClusterConfig.from_file(
    str(config_dir / "templates" / "lugus.json")
)

# ---------------------------------------------------------------------------
# 1. Sampler: LammpsSampler (ACE committee-uncertainty MD)
# ---------------------------------------------------------------------------
lammps_sampler = LammpsSampler(
    remote_fs=musica_gpu_fs,
    cluster_config=musica_gpu_cluster,
    template_path=config_dir / "templates" / "lammps_ace.in.template",
    data_path=calchome / "inputs" / "surface_0.data",
    element_mapping={1: "Cu", 2: "H", 3: "O"},
    dump_frequency=2000,
    continue_from_previous=True,
    backend="ace",
    lammps_pair_style="pace product",
    lammps_args="-k on g 1 -sf kk -pk kokkos newton on neigh half",
    remote_lammps_executable_path=(
        "/data/fs201236/nu90319/software/lammps-pace-kokkos/src/build/lmp"
    ),
    stub=STUB,
)

# ---------------------------------------------------------------------------
# 1b. Selector: CommitteeUncertaintySelector (annotate, no reduction)
# ---------------------------------------------------------------------------
committee_selector = CommitteeUncertaintySelector(
    remote_fs=datalab_gpu_fs,
    cluster_config=datalab_gpu_cluster,
    cutoff_radius=4.0,  # matches the paper's aggregation radius
    backend="ace",
    stub=STUB,
)

# ---------------------------------------------------------------------------
# 2. Selector: ROIExtractor (find + carve ROIs from the tagged trajectory)
# ---------------------------------------------------------------------------
class ThresholdSchedule(Schedule):
    """ROI-seeding threshold (eV/A) per AL iteration: lowered as the
    committee improves and fewer atoms stay above the starting value
    (run3's iteration 2 found only 3 ROIs at 0.03)."""

    # First iteration each value applies from; the last one holds onwards.
    THRESHOLDS = {1: 0.03, 2: 0.02, 3: 0.01}

    def get_kwargs(self, iteration_idx: int) -> dict:
        start = max(
            (i for i in self.THRESHOLDS if i <= iteration_idx), default=1
        )
        return {"threshold": self.THRESHOLDS[start]}


roi_extractor = ROIExtractor(
    remote_fs=lugus_fs,
    cluster_config=lugus_cluster,
    threshold=0.03,
    cluster_cutoff=3.0,
    box_x=9.0,
    box_y=9.0,
    box_z_below=10.0,
    box_z_above=12.0,  # asymmetric: solvent headspace above the interface
    buffer=2.0,
    protect_radius=4.0,  # must match EmbeddingAnnealer.anneal_cutoff below
    specorder=species,
    topology_mode="interface",
    remove_species=["O", "H"],
    phase_species=["Cu"],
    phase_cutoff=6.0,
    max_num_structures=20,
    cleanup_mode="molecule",
    solvent="H2O",
    normal_patch_radius=5.0,
    stub=STUB,
)

# ---------------------------------------------------------------------------
# 3. Annealer: EmbeddingAnnealer (two-stage frozen-core anneal per box)
# ---------------------------------------------------------------------------
embedding_annealer = EmbeddingAnnealer(
    remote_fs=lugus_fs,
    cluster_config=lugus_cluster,
    lammps_path=(
        "/home/nunglert/software/lammps-pace-cpu/src/build/lmp"
    ),
    pair_style="pace",
    species=species,
    masses=masses,
    anneal_cutoff=4.0,  # matches ROIExtractor.protect_radius above
    topology_mode="interface",
    anneal_stages=[
        {
            "species": ["Cu"],
            "temperatures": [300.0, 600.0, 300.0],
            "run_steps": [25000, 50000],
            "pressure_xy": 1.0,
        },
        {
            "species": ["H", "O"],
            "temperatures": [300.0, 300.0],
            "run_steps": [50000],
            "pressure_z": 1.0,
        },
    ],
    roi_repel_margin=0.5,
    roi_repel_epsilon=10.0,
    roi_repel_wall_cutoff=1.0,
    z_wall_margin=1.0,
    z_wall_cutoff=1.0,
    array_job=True,
    num_parallel=20,
    stub=STUB,
)

# ---------------------------------------------------------------------------
# 2b. Evaluator: VaspD3Evaluator (RPBE in VASP + D3 zero-damping incl. three-body)
# ---------------------------------------------------------------------------
KSPACING_ESTIMATE = 0.274

vasp_evaluator = VaspD3Evaluator(
    d3={"method": "RPBE", "damping": "d3zero", "atm": True},
    remote_fs=musica_vasp_fs,
    cluster_config=musica_vasp_cluster,
    num_parallel=20,
    n_processors=4,
    launcher=(
        "mpirun --bind-to none -x OMP_NUM_THREADS -x MKL_THREADING_LAYER -np"
    ),
    time_limit="0-06:00:00",
    incar_kwargs={
        "xc": "RPBE",
        "encut": 850,
        "ediff": 1e-5,
        "ismear": 0,
        "sigma": 0.05,
        "gamma": True,
        "kspacing": KSPACING_ESTIMATE,
        "lwave": False,
        "lcharg": False,
        "lreal": "Auto",
        "algo": "Fast",
        "ncore": 1,
        "kpar": 1,
        "prec": "Accurate",
        "setups": {"base": "minimal", "H": "_h", "O": "_h"},
        "nelm": 150,
    },
    remote_savepath=f"{musica_vasp_cluster.savepath}/run5",
    required_fraction=0.9,
    stub=STUB,
)

# ---------------------------------------------------------------------------
# 4. Trainer: AceModelTrainer (pacemaker ensemble)
# ---------------------------------------------------------------------------
ace_trainer = AceModelTrainer(
    remote_fs=datalab_gpu_fs,
    cluster_config=datalab_gpu_cluster,
    config_file=config_dir / "ace_config_gpu.yaml",
    num_models=8,
    keep_best=5,
    num_parallel=8,
    stub=STUB,
)

# ---------------------------------------------------------------------------
# Active Learning Loop
# ---------------------------------------------------------------------------
stages = [
    Stage(
        name="sampler",
        actor=lammps_sampler,
        combine=False,
        output_extension="extxyz",
    ),
    Stage(
        name="uncertainty_select",
        actor=committee_selector,
        combine=False,
        output_extension="extxyz",
        extra_inputs={
            "model_files": InputSource(
                stage="trainer", accumulate=False, include_current=False
            )
        },
    ),
    Stage(
        name="selector",
        actor=roi_extractor,
        combine=False,
        schedule=ThresholdSchedule(num_iterations=10),
        output_extension="dir",
    ),
    Stage(
        name="annealer",
        actor=embedding_annealer,
        combine=False,
        output_extension="extxyz",
        extra_inputs={
            "pair_coeff_path": InputSource(
                stage="trainer", accumulate=False, include_current=False
            )
        },
    ),
    Stage(
        name="evaluator",
        actor=vasp_evaluator,
        combine=True,  # trainer sees the whole accumulated DFT set
        output_extension="extxyz",
    ),
    Stage(
        name="trainer",
        actor=ace_trainer,
        combine=False,
        output_extension="yaml",
        initial_input=data_dir / "seed_split" / "seed.xyz",
        extra_inputs={
            "initial_potentials": InputSource(
                stage="trainer", accumulate=False, include_current=False
            )
        },
    ),
]

al_handler = StagedActiveLearningHandler(
    stages=stages,
    calchome=calchome / "calchome",
    num_iterations=10,  # iteration 0 = bootstrap train; iteration 1 = 1 full cycle
    entry_stage="trainer",
)

al_handler.run()
