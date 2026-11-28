"""Hyperparameters, paths, and constants for BhojpuriGPT."""

from dataclasses import dataclass
from pathlib import Path

SEED = 42

# Dataset
DATASET_NAME = "Satyam810/BhojpuriCorpus"
TEXT_COLUMN = "text"
SOURCE_COLUMN = "source"
INCLUDE_NC_LICENSED_SOURCES = True  # ~22% of corpus (jnu_bhltr, iit_bhu) is CC BY-NC-SA 4.0
NC_SOURCES = {"jnu_bhltr", "iit_bhu"}

# Splits & Filtering
TRAIN_RATIO = 0.90
VAL_RATIO = 0.05
TEST_RATIO = 0.05

MIN_TEXT_CHARS = 20
MIN_DEVANAGARI_RATIO = 0.5
MAX_WORD_LENGTH = 25
REPETITION_MIN_UNIQUE_RATIO = 0.30
LENGTH_OUTLIER_PERCENTILE = 99.5
NEAR_DEDUP_THRESHOLD = 0.75
MINHASH_NUM_PERM = 64

# Tokenizer & Sequence Packing
VOCAB_SIZE = 12000
MIN_FREQUENCY = 5
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
MAX_SEQ_LENGTH = 768
BLOCK_SIZE = MAX_SEQ_LENGTH

# Model (~6.0M params)
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 704
NUM_LAYERS = 4
NUM_ATTENTION_HEADS = 8
NUM_KV_HEADS = 4
RMS_NORM_EPS = 1e-5
ROPE_THETA = 10000.0
ATTENTION_DROPOUT = 0.1
TIE_WORD_EMBEDDINGS = True

# Training
NUM_EPOCHS = 15
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.1
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
SAVE_STEPS = 250
EVAL_STEPS = 250
LOGGING_STEPS = 50
EARLY_STOP_PATIENCE = 4
EARLY_STOP_THRESHOLD = 0.01


@dataclass
class ProjectPaths:
    """Resolved output directories for data, tokenizer, checkpoints, and final model."""

    project_dir: Path = Path("outputs")

    @property
    def clean_data_dir(self) -> Path:
        return self.project_dir / "clean_data"

    @property
    def tokenizer_dir(self) -> Path:
        return self.project_dir / "tokenizer"

    @property
    def checkpoint_dir(self) -> Path:
        return self.project_dir / "checkpoints"

    @property
    def final_model_dir(self) -> Path:
        return self.project_dir / "final_model"

    def ensure(self) -> None:
        """Create all output directories if they do not exist."""
        for p in [
            self.clean_data_dir,
            self.tokenizer_dir,
            self.checkpoint_dir,
            self.final_model_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)
