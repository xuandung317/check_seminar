#!/usr/bin/env python3
"""Convenience root entrypoint for ParetoServe Hardware & Latency Monitor."""
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.monitor import main

if __name__ == "__main__":
    main()
