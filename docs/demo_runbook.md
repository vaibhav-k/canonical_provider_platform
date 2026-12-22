# Perspecta demo: Fabric runbook

Synthetic records and public NPPES only. No Perspecta data.

## What is in Fabric today

| Item | Name | State |
| --- | --- | --- |
| Workspace | `perspecta-demo-dev` (Fabric trial) | created |
| Lakehouse | `demo`, with schemas | created |
| Environment | `npifinder-env` | holds the wheel you upload |

Not built yet: the ingest and refresh pipelines, the Gold warehouse and dbt models,
the serving database, the User Data Functions, the Power BI report, security roles
and the qa and prod workspaces. Until then, search and review run in notebook 04.

## 1. Make the data (laptop, once)

From the project folder, with the package installed (`pip install -e .`). The NPPES
zip can be given as it is:

```powershell
npifinder-data nppes "$env:USERPROFILE\Downloads\NPPES_Data_Dissemination_December_2026_V2.zip" data\nppes.csv --states TX OK AR --taxonomy-map reference\nucc_taxonomy_26_1.csv
npifinder-canonical slice --registry data\nppes.csv --out data\slice --providers 1000
```

Start with 1,000 providers (about 30,000 records). On a two-core test machine a run
of that size took about 3.5 minutes without Azure OpenAI.

## 2. Load Fabric (once)

1. In `demo`, under **Files**, make a folder `demo`, then upload the `data\slice`
   folder into it and rename it to `data`, so that `Files/demo/data/records.csv`
   exists.
2. In `npifinder-env`, add `dist\npi_finder-0.6.0-py3-none-any.whl` as a custom
   library, then **Publish**. Publishing takes several minutes.
3. In the workspace, **Import > Notebook** the four files in `fabric\notebooks`.
4. In each notebook, attach the `demo` lakehouse as default and pick `npifinder-env`.

## 3. Run

Run `01_bronze`, `02_match`, `03_canonical`, then `04_search_and_review`.

Check: `bronze.records` has as many rows as `records.csv`, and `silver.matches` has
the same number.

To record a decision, set `ITEM` in notebook 04, run that cell, then run 02 and 03.
The record leaves the exception list.

## Azure OpenAI (optional)

Put the key in Key Vault, then set `KEY_VAULT`, `VAULT_ENTRY`, `ENDPOINT` and
`DEPLOYMENT` in notebook 02. Never type the key into a notebook.

## Start again

Delete `Files/demo/run` and `Files/demo/decisions.csv`, then run from 01. The tables
`silver.history` and `silver.run_log` grow with each run; drop them too.

## Test matching on a second public source

This hides the NPI in CMS's clinician file and checks whether matching finds it.
It runs on the laptop and needs nothing from Perspecta.

1. Download the Doctors and Clinicians national downloadable file (CSV) from
   <https://data.cms.gov/provider-data/dataset/mj5m-pzi6>. Do not put it in git.
2. Run:

```powershell
npifinder-canonical dac --file "$env:USERPROFILE\Downloads\DAC_NationalDownloadableFile.csv" --registry data\nppes.csv --out data\dac --clinicians 2000
```

`data\nppes.csv` is the NPPES extract for TX, OK and AR made above. The figures are
printed and saved in `data\dac\score.json`; `matches.csv` shows each record.
Add `--llm` to ask Azure OpenAI about doubtful records, using the values in `.env`.

CMS and NPPES share some enrolment data, so expect better figures than on a private
source.
