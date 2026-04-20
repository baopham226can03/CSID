#!/usr/bin/env python
"""
Simple test script to verify imports work correctly.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except Exception as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except Exception as e:
        print(f"✗ Transformers import failed: {e}")
        return False
    
    try:
        from src.CSID import RobertaClassifierCSI
        print("✓ CSID model imported")
    except Exception as e:
        print(f"✗ CSID import failed: {e}")
        return False
    
    try:
        from utils.load_data import load_articles, load_reframing
        print("✓ Data loading utilities imported")
    except Exception as e:
        print(f"✗ Data utilities import failed: {e}")
        return False
    
    print("\n✅ All imports successful!")
    print(f"CUDA available: {torch.cuda.is_available()}")
    return True

if __name__ == '__main__':
    success = test_imports()
    sys.exit(0 if success else 1)
