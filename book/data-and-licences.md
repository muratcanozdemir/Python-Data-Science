# Data and licences

What each chapter downloads, under what terms, and where the weights it uses are pinned. The terms are the ones the source or the chapter states; where none is stated, this page says so. It is a guide, not legal advice: read the source's own terms before reusing anything commercially.

Nothing here is redistributed. Every dataset is downloaded on first use into `book/data/`, which Git ignores, and every download is checked against what was published.

## Datasets

| Chapter | Data | Terms as stated | Take care with |
|---|---|---|---|
| 2 | US firearm background checks (BuzzFeed News extraction) | MIT | |
| 3 | Titanic passengers (OpenML 40945) | Public on OpenML | |
| 4 | MovieLens 100K | GroupLens does not allow redistribution | Research use; ask GroupLens before commercial use |
| 5, 6 | None (generated) | | |
| 7 | Bitcoin daily price (Blockchain.com charts API) | None stated here | The API's own terms |
| 8 | MNIST (through Keras) | None stated here | |
| 9 | SKAB pump recordings | GPL-3.0 | Copyleft |
| 10 | Case Western Reserve bearing recordings | None stated here | |
| 11, 19, 20, 37 | Shakespeare (TensorFlow's copy); enwik8, the first 100 million bytes of English Wikipedia | Public domain; GFDL | enwik8 is share-alike |
| 12, 26 | EuroSAT images | MIT | |
| 13 | Banking77 | CC BY 4.0 | |
| 14 | MineThatData e-mail test | None stated by the author | Downloaded, never copied |
| 15 | SciFact claims and abstracts | Claims CC BY 4.0; abstracts ODC-By 1.0 | |
| 16 | NASA C-MAPSS | NASA states none; the Zenodo copy is CC BY 4.0 | |
| 17 | ogbn-arxiv | ODC-By | |
| 18 | 35 OpenML-CC18 tables | Public on OpenML | |
| 21 | American Community Survey microdata | US government statistics | |
| 22 | M5 sales (Zenodo copy of Kaggle's data) | CC BY 4.0 | |
| 23 | Speech Commands v0.02 (a Hugging Face upload) | CC BY 4.0 | |
| 24 | Pavia University scene | None stated | Downloaded from a pinned mirror, never copied |
| 25 | Online Retail II invoices (a Hugging Face copy of the UCI file, pinned by commit) | CC BY 4.0 on the UCI page | A third-party package says the donor allowed non-commercial use only; the UCI page is the source cited here |
| 27 | 20 "classical" ADBench tables (GitHub, pinned by commit) | The ADBench repository is BSD-2-Clause; each table comes from an older source (ODDS, UCI) | The tables keep their sources' own terms, which ADBench does not restate |
| 28 | ogbn-arxiv (as chapter 17) | ODC-By | |
| 29 | Speech Commands v0.02 (as chapter 23) | CC BY 4.0 | |
| 30 | SciFact, the authors' own release with SUPPORT and CONTRADICT labels (S3 bucket of the Allen Institute for AI, pinned by checksum) | Claims CC-BY-4.0; abstracts ODC-By 1.0 | The BEIR copy used in chapter 15 has no verdict labels |
| 31 | American Community Survey microdata, California 2018 (as chapter 21) | US government statistics | Only age, schooling, hours worked and sex are read |
| 32 | CORD v2 validation and test receipts (a Hugging Face copy by Naver Clova, pinned by commit and checksum) | CC BY 4.0 | Tesseract (Apache-2.0) is a program, not a download: install it from your system packages |
| 33 | WikiText-103 (a Hugging Face copy of Salesforce's release, pinned by commit) | CC BY-SA 3.0 and GFDL | Share-alike: the text is downloaded, never copied into the repository |
| 34 | Genomic Benchmarks, curated copy (Hugging Face, pinned by commit): human non-TATA promoters and human enhancers (Cohn) | CC BY 4.0 | The sequences are from the human genome; the benchmark's code is Apache-2.0 |
| 35 | TDC ADMET benchmark group: Caco-2, lipophilicity, aqueous solubility, blood-brain barrier, hERG, Ames (a Hugging Face copy marked MIT, pinned by commit) | MIT on the copy; each task keeps its source's terms | The copy is not TDC's own distribution; two test molecules of the solubility task that RDKit cannot read are dropped |
| 36 | Eight formulas (kinetic energy, gravity, pendulum, relativistic mass, Boltzmann factor, reduced mass, Kepler, oscillator) sampled by the chapter | Generated here; the formulas are textbook physics | No download. The selection follows the Feynman Symbolic Regression Database (Udrescu and Tegmark, 2020) but not its files |
| 38 | SUPPORT2, 9,105 hospitalised adults (UCI repository, pinned by checksum; the study's own data are at hbiostat.org/data) | None stated: the UCI page says "see linked dataset" | Downloaded, never copied. Patient-level data, de-identified by the study. Only the day-3 measurements are used; the survival estimates in the file are used as rivals, not as inputs |
| 39 | Turing Change Point Dataset, 31 of its 42 series (GitHub, pinned by commit and checksums): the series that the authors can redistribute, with five annotators' marks each | MIT on the repository | The series come from other sources (economics, health, industry) and keep their own terms, which the repository does not restate; ten series are not in the repository for that reason and are not used |
| 40 | MedMNIST+ at 224 pixels: BreastMNIST, PneumoniaMNIST, RetinaMNIST, OrganCMNIST and BloodMNIST (Zenodo, pinned by record and checksum) | CC BY 4.0 | DermaMNIST is CC BY-NC 4.0 and is not used. The images are standardised versions of public datasets that keep their sources' own terms; the pool and test images are kept only as 64-pixel copies and DINOv2 features in `book/data/medimg/` (not committed) |
| 41 | MovieLens 25M (the 25 million ratings of GroupLens, fetched from files.grouplens.org and checked by md5; the connection is verified against the `certifi` list of authorities, as this server's chain is not complete in every system store) | GroupLens does not allow redistribution | Research use; ask GroupLens before commercial use. The tag genome in the archive is not used: it is computed partly from the ratings |

## Pretrained weights

Each one is fetched at a fixed commit, so an upload made later cannot change a result. The commits are in the code: `foundation.py`, `fewlabels.py`, `intents.py`, `search.py`, `hypersigma.py`, `tabular.py`, `asr.py`, `rag.py`, `receipts.py`, `distill.py`, `genome.py`, `molecules.py`, `symbolic.py`, `squeeze.py`, `prognosis.py`, `changepoint.py`, `medical.py` and `coldstart.py`.

| Chapters | Weights | Licence | Take care with |
|---|---|---|---|
| 2, 7, 10, 22 and the ledger | Chronos-2 | Apache-2.0 | |
| 12, 24, 26 | DINOv2-small | Apache-2.0 | |
| 13, 15 | all-MiniLM-L6-v2 | Apache-2.0 | |
| 15 | bge-small-en-v1.5 | MIT | |
| 15 | ms-marco-MiniLM-L6-v2 reranker | Apache-2.0 | Trained on MS MARCO, whose data is offered for non-commercial research |
| 18, 27 | TabPFN v2 | Prior Labs License ("Built with PriorLabs-TabPFN") | Newer TabPFN weights are not licensed for commercial use, so v2 is pinned |
| 18 | TabICLv2 | BSD-3-Clause | |
| 24 | HyperSIGMA | Apache-2.0 | |
| 29 | Whisper-tiny | Apache-2.0 on its Hugging Face model card | OpenAI's own repository states the MIT licence for Whisper's code and weights; either is permissive |
| 30 | nli-deberta-v3-xsmall reader | Apache-2.0 | Trained on SNLI and MultiNLI |
| 30 | DeBERTa-v3-large-mnli-fever-anli-ling-wanli reader | MIT | Trained on MultiNLI, FEVER, ANLI, LingNLI and WANLI |
| 33 | Pythia-70M (the teacher) | Apache-2.0 | Trained on the Pile, which includes Wikipedia: it may have read the articles it is scored on |
| 34 | HyenaDNA tiny (1k sequence length) | BSD-3-Clause | Its modelling code ships with the weights (`trust_remote_code`): read at the pinned commit, it imports only PyTorch and transformers |
| 35 | MoLFormer-XL-both-10pct | Apache-2.0 | Its modelling code ships with the weights (`trust_remote_code`): read at the pinned commit, it imports only PyTorch and transformers |
| 36 | PySR 2.7.3 (Apache-2.0), with SymbolicRegression.jl and Julia 1.10 or later | Apache-2.0 (PySR and SymbolicRegression.jl), MIT (Julia) | The Python packages come from PyPI and pass through `gated`; Julia and its packages are downloaded on first use by `juliapkg` and are not scanned by it. Only the 1,560 runs need them, and the notebook reads their cached results |
| 37 | zstandard 0.26.0 (Python bindings to zstd) | BSD-3-Clause | Passes through `gated`; gzip, bzip2 and xz are in the Python standard library |
| 38 | No library beyond PyTorch and scikit-learn: the survival scores are written in `prognosis.py` | | Checked once, outside the project, against scikit-survival 0.28.0 (GPL-3.0-or-later): it is not a dependency of this repository, so its licence does not apply to it |
| 39 | No library and no pretrained weights: the detectors are written in `changepoint.py`, and the networks are trained on series the chapter makes up | | |
| 40 | DINOv2-small (as chapters 12, 24 and 26) | Apache-2.0 | Never trained on medical images; the small network is trained from scratch |
| 41 | all-MiniLM-L6-v2 (as chapters 13 and 15; the film's title and genres as one sentence) | Apache-2.0 | Trained on web text and may know famous films by name; the matrix factorisation is written in `coldstart.py` |

The code is GPL-3.0-only, except where a chapter credits another author.
