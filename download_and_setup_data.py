"""
Script to download and organize competition data.
This script will attempt to download data from Kaggle and organize it properly.
"""
import os
import subprocess
import sys
from pathlib import Path

def check_kaggle_credentials():
    """Check if Kaggle credentials are set up."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if kaggle_json.exists():
        print("[OK] Kaggle credentials found")
        return True
    else:
        print("[X] Kaggle credentials not found")
        print("\nTo set up Kaggle credentials:")
        print("1. Go to https://www.kaggle.com/")
        print("2. Navigate to Settings, then API section")
        print("3. Click 'Create New Token' to download kaggle.json")
        print(f"4. Place kaggle.json in: {kaggle_dir}")
        return False

def download_data():
    """Download competition data using Kaggle CLI."""
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    
    print("Attempting to download competition data...")
    print(f"Working directory: {project_dir}")
    
    try:
        result = subprocess.run(
            ["kaggle", "competitions", "download", "-c", "shl-intern-hiring-assessment-2025"],
            capture_output=True,
            text=True,
            check=True
        )
        print("[OK] Download successful!")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("[X] Download failed:")
        print(e.stderr)
        return False
    except FileNotFoundError:
        print("[X] Kaggle CLI not found. Installing...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "kaggle"], check=True)
            print("[OK] Kaggle CLI installed. Please run this script again.")
        except:
            print("[X] Failed to install Kaggle CLI")
        return False

def main():
    """Main function to download and organize data."""
    print("="*60)
    print("Grammar Scoring Project - Data Download & Setup")
    print("="*60)
    
    # Check credentials
    has_credentials = check_kaggle_credentials()
    
    if not has_credentials:
        print("\n" + "="*60)
        print("Please set up Kaggle credentials first.")
        print("See KAGGLE_SETUP.md for detailed instructions.")
        print("="*60)
        return
    
    # Download data
    success = download_data()
    
    if success:
        # Organize data
        print("\nOrganizing downloaded data...")
        from organize_data import organize_competition_data
        organize_competition_data()
    else:
        print("\n" + "="*60)
        print("Download failed. You can:")
        print("1. Set up Kaggle credentials and try again")
        print("2. Download manually from Kaggle and run organize_data.py")
        print("="*60)

if __name__ == "__main__":
    main()
