"""
Shared pytest configuration and fixtures for FlashGRPO tests.
"""

import pytest
import torch
import warnings
import os


def pytest_configure(config):
    """Configure pytest settings."""
    # Suppress specific warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="torch")
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
    
    # Set environment variables for testing
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers."""
    for item in items:
        # Mark GPU tests
        if "cuda" in item.nodeid.lower() or any(
            mark.name == "skipif" and "cuda" in str(mark.args) 
            for mark in item.iter_markers()
        ):
            item.add_marker(pytest.mark.gpu)
        
        # Mark slow tests  
        if "benchmark" in item.nodeid.lower() or "integration" in item.nodeid.lower():
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="session")
def device():
    """Session-wide device fixture."""
    if torch.cuda.is_available():
        # Clean up any existing allocations
        torch.cuda.empty_cache()
        return "cuda"
    return "cpu"


@pytest.fixture(scope="session") 
def cuda_device_info():
    """Get CUDA device information if available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    props = torch.cuda.get_device_properties(0)
    return {
        'name': props.name,
        'major': props.major,
        'minor': props.minor, 
        'total_memory': props.total_memory,
        'multi_processor_count': props.multi_processor_count
    }


@pytest.fixture
def small_vocab_size():
    """Small vocabulary size for fast tests."""
    return 1000


@pytest.fixture
def medium_vocab_size():
    """Medium vocabulary size for realistic tests."""
    return 10000


@pytest.fixture  
def large_vocab_size():
    """Large vocabulary size for stress tests."""
    return 50000


@pytest.fixture
def small_model_config():
    """Small model configuration for fast tests."""
    return {
        'vocab_size': 1000,
        'hidden_size': 128,
        'num_layers': 2,
        'batch_size': 2,
        'seq_len': 32
    }


@pytest.fixture
def medium_model_config():
    """Medium model configuration for realistic tests."""
    return {
        'vocab_size': 10000,
        'hidden_size': 512,
        'num_layers': 6,
        'batch_size': 4,
        'seq_len': 128
    }


@pytest.fixture
def large_model_config():
    """Large model configuration for stress tests.""" 
    return {
        'vocab_size': 32000,
        'hidden_size': 2048,
        'num_layers': 12,
        'batch_size': 2,
        'seq_len': 256
    }


@pytest.fixture
def random_seed():
    """Set random seed for reproducible tests."""
    seed = 42
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    return seed


@pytest.fixture(autouse=True)
def cleanup_cuda():
    """Automatically clean up CUDA memory after each test."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def dtype_configs():
    """Different dtype configurations to test."""
    configs = [
        {'H_dtype': torch.bfloat16, 'W_dtype': torch.bfloat16, 'name': 'bf16'},
        {'H_dtype': torch.float16, 'W_dtype': torch.float16, 'name': 'fp16'},
    ]
    
    # Only test fp32 on CPU or for small models
    if not torch.cuda.is_available():
        configs.append({
            'H_dtype': torch.float32, 'W_dtype': torch.float32, 'name': 'fp32'
        })
    
    return configs


class TensorFactory:
    """Factory for creating test tensors with consistent properties."""
    
    def __init__(self, device="cuda", seed=42):
        self.device = device
        self.seed = seed
        
    def create_hidden_states(self, B, T, K, dtype=torch.bfloat16):
        """Create hidden states tensor."""
        torch.manual_seed(self.seed)
        return torch.randn(B, T, K, device=self.device, dtype=dtype)
    
    def create_weight_matrix(self, V, K, dtype=torch.bfloat16):
        """Create weight matrix tensor."""
        torch.manual_seed(self.seed + 1)
        return torch.randn(V, K, device=self.device, dtype=dtype)
    
    def create_input_ids(self, B, T, V):
        """Create input IDs tensor."""
        torch.manual_seed(self.seed + 2)
        return torch.randint(1, V, (B, T), device=self.device)
    
    def create_old_logps(self, B, T, mean=-6.0, std=1.0):
        """Create old log probabilities."""
        torch.manual_seed(self.seed + 3)
        return torch.randn(B, T, device=self.device, dtype=torch.float32) * std + mean
    
    def create_completion_mask(self, B, T, completion_ratio=0.5):
        """Create completion mask."""
        mask = torch.zeros(B, T, device=self.device, dtype=torch.float32)
        start_idx = int(T * (1 - completion_ratio))
        mask[:, start_idx:] = 1.0
        return mask
    
    def create_advantages(self, B, mean=0.0, std=1.0):
        """Create advantages tensor."""
        torch.manual_seed(self.seed + 4)
        return torch.randn(B, device=self.device, dtype=torch.float32) * std + mean
    
    def create_bias(self, V):
        """Create bias tensor."""
        torch.manual_seed(self.seed + 5)
        return torch.randn(V, device=self.device, dtype=torch.float32) * 0.1


@pytest.fixture
def tensor_factory(device):
    """Tensor factory fixture."""
    return TensorFactory(device=device)


# Performance testing utilities
class PerformanceMonitor:
    """Monitor performance during tests."""
    
    def __init__(self):
        self.measurements = {}
        
    def start_measurement(self, name):
        """Start measuring an operation."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.measurements[name] = {'start': torch.cuda.Event(enable_timing=True)}
        self.measurements[name]['start'].record()
        
    def end_measurement(self, name):
        """End measuring an operation."""
        if name not in self.measurements:
            raise ValueError(f"No measurement started for {name}")
            
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        self.measurements[name]['end'] = end_event
        self.measurements[name]['time_ms'] = (
            self.measurements[name]['start'].elapsed_time(end_event)
        )
        
    def get_time(self, name):
        """Get measured time in milliseconds."""
        if name not in self.measurements or 'time_ms' not in self.measurements[name]:
            raise ValueError(f"No completed measurement for {name}")
        return self.measurements[name]['time_ms']


@pytest.fixture
def performance_monitor():
    """Performance monitoring fixture."""
    return PerformanceMonitor()
