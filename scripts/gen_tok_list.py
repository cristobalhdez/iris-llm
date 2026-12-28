#!/usr/bin/env python3
"""Emit a comma-joined synthetic token list of length N (same formula as the gates)."""
import sys

n = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(n)))
