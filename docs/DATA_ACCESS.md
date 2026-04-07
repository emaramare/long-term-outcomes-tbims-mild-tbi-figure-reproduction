# Data Access

## Important restriction
This repository does not redistribute TBIMS raw or processed data.

## Required source files
Place the following files under `data/raw/TBIMS_Raw_Database/`:

### Raw data
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Data/Form1.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Data/Form2.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Data/TBIID.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Data/TBIIDMulti.csv`

### Codebook / variable reference files
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/Form1_DD.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/Form1_Codes.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/Form2_DD.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/Form2_Codes.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/TBIID_DD.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/TBIID_Codes.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/TBIIDMulti_DD.csv`
- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/TBIIDMulti_Codes.csv`

### Optional but recommended
- `data/raw/TBIMS_Raw_Database/TBIMS Data Dictionary.docx`

## What if my TBIMS folder uses a slightly different layout?
- Several copied scripts already support both `Data/...` and `TBIMS_Raw_Data/...` patterns.
- The public runner assumes the files have been placed under the paths listed above.

## Why there are empty data folders in the repo
- They show the expected layout.
- They make the setup instructions concrete.
- They are intentionally empty in the public Git repository.
