# Kaggle API Setup Instructions

To download the competition data, you need to set up Kaggle API credentials:

## Steps:

1. Get your Kaggle API credentials:
   - Visit https://www.kaggle.com/ and sign in.
   - Open Account settings (click on your profile picture → Settings).
   - In the "API" section click "Create New Token"; a `kaggle.json` file will be downloaded.

2. Place the `kaggle.json` file:
   - Create the directory `C:\Users\<YourUsername>\.kaggle\` if it doesn't exist.
   - Copy `kaggle.json` into that directory and ensure the filename is exactly `kaggle.json`.

3. Set proper permissions (Windows):
   - Right-click `kaggle.json` → Properties → Security and ensure only your user account has read access.

4. Download the data using the Kaggle CLI:
   ```bash
   cd d:\grammar_scoring_project
   kaggle competitions download -c shl-intern-hiring-assessment-2025
   ```

5. Extract the downloaded zip file:
   ```bash
   # The download will create a zip file, extract it:
   Expand-Archive -Path shl-intern-hiring-assessment-2025.zip -DestinationPath .
   ```

6. Organize the files:
   - Move `.wav` files into `audio_files/`.
   - Keep `train.csv` and `test.csv` in the project root.

## Alternative: Manual Download

If you prefer to download manually:
1. Go to the competition page and open the "Data" tab.
2. Download the files and extract them as described above.
