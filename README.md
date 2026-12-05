# EMG Elbow Angle Estimation

Course project for Columbia University COMS E6998-007. We compare three levels of agent autonomy with and without literature retrieval for continuous elbow-angle estimation from biceps EMG.

## Project materials

- [Project plan (PDF)](docs/EMG_Agent_Project_Plan.pdf) and [editable Word version](docs/EMG_Agent_Project_Plan.docx)
- [Final Project Proposal (PDF)](docs/Original_Project_Proposal.pdf) — research objectives, agent workflow, and evaluation plan.
- [Seven-task project checklist](docs/EMG_Project_Checklist.png)
- [Dataset guide, split definitions, and source attribution](data/README.md)
- [Recording manifest](data/manifest.csv)

## Paper retrieval (step three)

The [paper retrieval package](paper_retrieval/README.md) uses the supplied
[literature pack](EMG_Literature_Pack/README.md)'s primary-source chunks and shared
BM25 search code. It saves a corpus snapshot for shared experimental runs and
provides an agent-facing search function with citation/provenance metadata and
query logs. See its README for build/search commands and the development corpus's
relationship to the externally chosen formal paper subset.

## Using the data

The prepared CSVs are available under `data/`. Use the 24 training recordings and 6 validation recordings for development. Reserve the 30 test recordings for final evaluation. The agent receives EMG history as input. Supply test targets only to the evaluator after predictions are finalized. The loading example in the dataset guide assumes that the working directory is `data/`.

The prepared data derive from [Toro-Ossaba and Tejada's EMG elbow dataset](https://doi.org/10.5281/zenodo.7946782), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset guide for the transformations.
