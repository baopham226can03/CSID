"""
Package creation script for conference submission.
Creates a clean ZIP file ready for submission.
"""

import os
import zipfile
from pathlib import Path
import shutil

# Configuration
PROJECT_NAME = "ICCIES2026_198_NguyenHongVu"
EXCLUDE_PATTERNS = [
    '__pycache__',
    '*.pyc',
    '*.pyo',
    '.git',
    '.gitignore',
    'venv',
    '.venv',
    'logs',
    '*.log',
    '.DS_Store',
    'Thumbs.db',
    '.vscode',
    '.idea',
    '*.m',  # Checkpoints (too large)
    '*.pth',
    '*.pt',
]

# Optional: Exclude data files if too large
EXCLUDE_DATA = False  # Set to True if package > 50MB

def should_exclude(path):
    """Check if file/folder should be excluded."""
    path_str = str(path)
    
    for pattern in EXCLUDE_PATTERNS:
        if pattern.startswith('*'):
            if path_str.endswith(pattern[1:]):
                return True
        elif pattern in path_str:
            return True
    
    # Optionally exclude data files
    if EXCLUDE_DATA and path_str.endswith('.pkl'):
        return True
    
    return False

def create_package():
    """Create submission package."""
    print("="*60)
    print("CSID SUBMISSION PACKAGE CREATOR")
    print("="*60)
    
    # Get current directory
    source_dir = Path.cwd()
    output_file = source_dir.parent / f"{PROJECT_NAME}.zip"
    
    print(f"\nSource: {source_dir}")
    print(f"Output: {output_file}")
    
    # Create ZIP
    with zipfile.ZipFile(output_file, 'w', zipfile.ZIP_DEFLATED) as zipf:
        file_count = 0
        
        for root, dirs, files in os.walk(source_dir):
            # Filter directories
            dirs[:] = [d for d in dirs if not should_exclude(Path(root) / d)]
            
            for file in files:
                file_path = Path(root) / file
                
                # Skip excluded files
                if should_exclude(file_path):
                    continue
                
                # Calculate archive name
                arcname = str(file_path.relative_to(source_dir.parent))
                
                # Add to ZIP
                zipf.write(file_path, arcname)
                file_count += 1
                
                if file_count % 10 == 0:
                    print(f"  Packaged {file_count} files...", end='\r')
        
        print(f"  Packaged {file_count} files...Done!  ")
    
    # Get file size
    size_mb = output_file.stat().st_size / (1024 * 1024)
    
    print("\n" + "="*60)
    print("PACKAGE CREATED SUCCESSFULLY!")
    print("="*60)
    print(f"📦 File: {output_file.name}")
    print(f"📊 Size: {size_mb:.2f} MB")
    print(f"📝 Files: {file_count}")
    
    if size_mb > 50:
        print(f"\n⚠️  Warning: Package is large ({size_mb:.2f} MB)")
        print("   Consider excluding data files (set EXCLUDE_DATA = True)")
    
    print("\n✅ Ready for submission!")
    print("\nNext steps:")
    print("1. Test the ZIP: Extract and run verify.py")
    print("2. Upload to conference submission system")
    print("3. Submit with PDF and copyright form")

if __name__ == '__main__':
    create_package()
