#!/usr/bin/env python
"""
Final verification script for CSID project.
Checks all components before submission.
"""

import os
import sys
from pathlib import Path

def check_file_exists(filepath, description):
    """Check if file exists and print result."""
    exists = os.path.exists(filepath)
    status = "✓" if exists else "✗"
    print(f"{status} {description}: {filepath}")
    return exists

def check_directory_exists(dirpath, description):
    """Check if directory exists and print result."""
    exists = os.path.isdir(dirpath)
    status = "✓" if exists else "✗"
    print(f"{status} {description}: {dirpath}")
    return exists

def check_imports():
    """Test all critical imports."""
    print("\n=== Testing Imports ===")
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except ImportError as e:
        print(f"✗ Transformers import failed: {e}")
        return False
    
    try:
        from models import RobertaClassifierCSI, train_model
        print("✓ CSID models imported")
    except ImportError as e:
        print(f"✗ Models import failed: {e}")
        return False
    
    try:
        from utils.load_data import load_articles
        print("✓ Data utilities imported")
    except ImportError as e:
        print(f"✗ Data utilities import failed: {e}")
        return False
    
    return True

def verify_structure():
    """Verify complete project structure."""
    print("\n=== Checking Project Structure ===")
    
    all_good = True
    
    # Core modules
    print("\n--- Core Modules ---")
    all_good &= check_file_exists("models/__init__.py", "Models package")
    all_good &= check_file_exists("models/csid_model.py", "CSID model")
    all_good &= check_file_exists("models/dataset.py", "Dataset classes")
    all_good &= check_file_exists("models/losses.py", "Loss functions")
    all_good &= check_file_exists("models/trainer.py", "Training pipeline")
    all_good &= check_file_exists("models/utils.py", "Utilities")
    
    # Legacy implementations
    print("\n--- Legacy Implementations ---")
    all_good &= check_file_exists("src/CSID.py", "Original CSID")
    # Note: sheepdog.py is optional baseline, not critical for submission
    check_file_exists("src/sheepdog.py", "SheepDog baseline (optional)")
    
    # Entry points
    print("\n--- Entry Points ---")
    all_good &= check_file_exists("main.py", "Main entry point")
    all_good &= check_file_exists("train.py", "Alternative training")
    all_good &= check_file_exists("evaluate.py", "Evaluation script")
    all_good &= check_file_exists("test_import.py", "Import test")
    
    # Documentation
    print("\n--- Documentation ---")
    all_good &= check_file_exists("README.md", "Main README")
    all_good &= check_file_exists("ARCHITECTURE.md", "Architecture doc")
    all_good &= check_file_exists("QUICKSTART.md", "Quick start")
    all_good &= check_file_exists("INSTALL.md", "Installation guide")
    all_good &= check_file_exists("DATA_NOTE.md", "Data note")
    all_good &= check_file_exists("SUBMISSION_CHECKLIST.md", "Submission checklist")
    all_good &= check_file_exists("PROJECT_SUMMARY.md", "Project summary")
    
    # Configuration
    print("\n--- Configuration ---")
    all_good &= check_file_exists("requirements.txt", "Requirements")
    all_good &= check_file_exists("config.yaml", "Config template")
    
    # Data directories
    print("\n--- Data Structure ---")
    all_good &= check_directory_exists("data", "Data directory")
    all_good &= check_file_exists("data/README_DATA.md", "Data README")
    all_good &= check_directory_exists("data/news_articles", "News articles")
    all_good &= check_directory_exists("data/reframings", "Reframings")
    all_good &= check_directory_exists("data/adversarial_test", "Adversarial tests")
    all_good &= check_directory_exists("data/veracity_attributions", "Attributes")
    
    # Utilities
    print("\n--- Utilities ---")
    all_good &= check_file_exists("utils/load_data.py", "Data loader")
    
    return all_good

def test_model_instantiation():
    """Test that model can be instantiated."""
    print("\n=== Testing Model Instantiation ===")
    try:
        from models import RobertaClassifierCSI
        import torch
        
        model = RobertaClassifierCSI(n_classes=4)
        param_count = sum(p.numel() for p in model.parameters())
        print(f"✓ Model created successfully")
        print(f"✓ Parameters: {param_count:,}")
        
        # Test forward pass with dummy data
        dummy_input = torch.randint(0, 1000, (2, 128))
        dummy_mask = torch.ones(2, 128)
        out1, out2, out3 = model(dummy_input, dummy_mask)
        print(f"✓ Forward pass successful")
        print(f"  - Attribute head output: {out1.shape}")
        print(f"  - Veracity head output: {out2.shape}")
        print(f"  - Contrastive embedding: {out3.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False

def main():
    """Run all verification checks."""
    print("="*60)
    print("CSID PROJECT VERIFICATION")
    print("="*60)
    
    # Change to project root
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    results = []
    
    # Check structure
    results.append(("Structure", verify_structure()))
    
    # Check imports
    results.append(("Imports", check_imports()))
    
    # Test model
    results.append(("Model", test_model_instantiation()))
    
    # Summary
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status} - {name}")
        all_passed &= passed
    
    print("="*60)
    
    if all_passed:
        print("\n🎉 ALL CHECKS PASSED!")
        print("✅ Project is ready for submission")
        return 0
    else:
        print("\n⚠️  SOME CHECKS FAILED")
        print("❌ Please fix issues before submission")
        return 1

if __name__ == '__main__':
    sys.exit(main())
