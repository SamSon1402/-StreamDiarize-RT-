"""StreamDiarize-RT: low-latency streaming multi-talker diarization."""
from .config import ExperimentConfig
from .evaluate import EvalResult, run_eval
from .streaming import StreamingPipeline

__version__ = "0.1.0"
__all__ = ["ExperimentConfig", "run_eval", "EvalResult", "StreamingPipeline"]
