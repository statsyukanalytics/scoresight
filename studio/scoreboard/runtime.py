"""Explicit ONNX device selection and T4-tuned session factory shared by OCR and layout detection."""
import os


def create_session(path, options, *, cuda_provider_options=None):
    import onnxruntime as ort

    device = os.environ.get('SCORESIGHT_DEVICE', 'cpu').lower()
    if device not in ('cpu', 'cuda'):
        raise ValueError('SCORESIGHT_DEVICE must be cpu or cuda')
    provider = 'CUDAExecutionProvider' if device == 'cuda' else 'CPUExecutionProvider'
    if device == 'cuda':
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()
        if provider not in ort.get_available_providers():
            raise RuntimeError('CUDA requested but onnxruntime-gpu is unavailable')
    providers = (
        [('CUDAExecutionProvider', dict(cuda_provider_options))]
        if device == 'cuda' and cuda_provider_options
        else [provider]
    )
    session = ort.InferenceSession(path, options, providers=providers)
    if provider not in session.get_providers():
        raise RuntimeError(f'{provider} failed to load; refusing silent CPU fallback')
    session.disable_fallback()
    return session


def create_t4_session(path):
    """Create an ONNX session tuned for 4-vCPU Cloud Batch VMs + NVIDIA T4 GPUs.

    - Disables thread busy-spinning so ORT threads never starve FFmpeg on n1-standard-4.
    - Uses HEURISTIC cuDNN algorithm selection on CUDA to prevent cold-start EXHAUSTIVE
      workspace benchmark stalls across batch sizes.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return create_session(
        str(path),
        options,
        cuda_provider_options={'cudnn_conv_algo_search': 'HEURISTIC'},
    )


def batch_frames(cuda_default=None):
    """Bound CPU work and speculative crops separately from GPU throughput."""
    is_cpu = os.environ.get('SCORESIGHT_DEVICE', 'cpu').lower() == 'cpu'
    default = (8 if cuda_default is None else min(32, int(cuda_default))) if is_cpu else (16 if cuda_default is None else int(cuda_default))
    value = int(os.environ.get('SCORESIGHT_BATCH_FRAMES', str(default)))
    if not 1 <= value <= 64:
        raise ValueError('SCORESIGHT_BATCH_FRAMES must be between 1 and 64')
    return value
