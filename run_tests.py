#!/usr/bin/env python3
"""
FlashGRPO Test Runner

Comprehensive test runner for FlashGRPO with different test categories
and hardware-specific optimizations.
"""

import argparse
import subprocess
import sys
import os
import torch
from pathlib import Path


def check_environment():
    """Check test environment and requirements."""
    print("=" * 60)
    print("FlashGRPO Test Environment Check")
    print("=" * 60)
    
    # Python version
    print(f"Python: {sys.version}")
    
    # PyTorch version and CUDA
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            print(f"  GPU {i}: {props.name} ({memory_gb:.1f} GB)")
    
    # Check Triton availability
    try:
        import triton
        print(f"Triton: {triton.__version__}")
    except ImportError:
        print("Triton: Not available")
        return False
    
    # Check FlashGRPO installation
    try:
        import flashgrpo
        print(f"FlashGRPO: {flashgrpo.__version__}")
    except ImportError:
        print("FlashGRPO: Not installed")
        return False
    
    print("=" * 60)
    return True


def run_test_category(category, args):
    """Run a specific test category."""
    
    base_cmd = [
        sys.executable, "-m", "pytest", 
        "tests/",
        "-v",
        f"--tb={args.traceback}",
    ]
    
    if args.coverage:
        base_cmd.extend(["--cov=flashgrpo", "--cov-report=term-missing"])
    
    if args.verbose:
        base_cmd.append("-s")
    
    if args.workers > 1:
        base_cmd.extend(["-n", str(args.workers)])
    
    # Category-specific settings
    if category == "unit":
        cmd = base_cmd + [
            "-m", "not gpu and not slow",
            "tests/test_utils.py"
        ]
        
    elif category == "gpu": 
        if not torch.cuda.is_available():
            print("Skipping GPU tests: CUDA not available")
            return True
        cmd = base_cmd + [
            "-m", "gpu",
            "tests/test_functional.py",
            "tests/test_grpo_integration.py",
            "tests/test_kernels.py"
        ]
        
    elif category == "integration":
        cmd = base_cmd + [
            "-m", "not slow", 
            "tests/test_grpo_integration.py"
        ]
        
    elif category == "all":
        cmd = base_cmd + ["tests/"]
        
    elif category == "fast":
        cmd = base_cmd + [
            "-m", "not slow and not gpu",
            "tests/"
        ]
        
    elif category == "slow":
        cmd = base_cmd + [
            "-m", "slow",
            "tests/"
        ]
        
    else:
        print(f"Unknown test category: {category}")
        return False
    
    # Add timeout
    if args.timeout:
        cmd.extend(["--timeout", str(args.timeout)])
    
    print(f"\nRunning {category} tests...")
    print(f"Command: {' '.join(cmd)}")
    print("-" * 60)
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode == 0


def run_linting():
    """Run code quality checks."""
    print("\nRunning code quality checks...")
    print("-" * 60)
    
    checks = [
        (["black", "--check", "flashgrpo/", "tests/", "examples/"], "Black formatting"),
        (["isort", "--check-only", "flashgrpo/", "tests/", "examples/"], "Import sorting"),
        (["flake8", "flashgrpo/", "tests/", "examples/"], "Flake8 linting"),
    ]
    
    all_passed = True
    for cmd, name in checks:
        print(f"Running {name}...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ {name} passed")
        else:
            print(f"✗ {name} failed")
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr)
            all_passed = False
        print()
    
    return all_passed


def generate_coverage_report(format="html"):
    """Generate coverage report."""
    print(f"\nGenerating {format} coverage report...")
    
    if format == "html":
        cmd = ["coverage", "html", "--directory", "htmlcov"]
        print("Coverage report will be in htmlcov/index.html")
    elif format == "xml":
        cmd = ["coverage", "xml"]
        print("Coverage report will be in coverage.xml")
    else:
        print(f"Unsupported coverage format: {format}")
        return False
    
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="FlashGRPO Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Test Categories:
  unit         - Fast unit tests (CPU only)
  gpu          - GPU-specific tests
  integration  - Integration tests
  fast         - All fast tests (unit + some integration)
  slow         - Slow/benchmark tests
  all          - All tests

Examples:
  python run_tests.py unit                    # Fast unit tests
  python run_tests.py gpu --verbose           # GPU tests with output
  python run_tests.py all --coverage          # All tests with coverage
  python run_tests.py fast --workers 4        # Parallel execution
        """
    )
    
    parser.add_argument(
        "category",
        choices=["unit", "gpu", "integration", "fast", "slow", "all"],
        help="Test category to run"
    )
    
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Generate coverage report"
    )
    
    parser.add_argument(
        "--coverage-format",
        choices=["html", "xml"],
        default="html",
        help="Coverage report format"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true", 
        help="Verbose output (show print statements)"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (requires pytest-xdist)"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        help="Test timeout in seconds"
    )
    
    parser.add_argument(
        "--traceback",
        choices=["short", "long", "line", "native"],
        default="short",
        help="Traceback verbosity"
    )
    
    parser.add_argument(
        "--lint",
        action="store_true",
        help="Run linting checks before tests"
    )
    
    parser.add_argument(
        "--no-env-check",
        action="store_true",
        help="Skip environment check"
    )
    
    args = parser.parse_args()
    
    # Environment check
    if not args.no_env_check:
        if not check_environment():
            print("Environment check failed!")
            return 1
    
    # Linting
    if args.lint:
        if not run_linting():
            print("Linting failed!")
            return 1
    
    # Run tests
    success = run_test_category(args.category, args)
    
    # Generate coverage report
    if args.coverage and success:
        generate_coverage_report(args.coverage_format)
    
    if success:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
