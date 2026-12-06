# Sound Names

Does converting a written name to an approximate sound help predict the race or ethnicity category recorded in Florida voter data? We use the primary Double Metaphone code for each first and last name. For example, Smith and Smyth both become `SM0`. The experiment uses written names throughout. [Double Metaphone](https://pypi.org/project/Metaphone/)

## Results on held-out names

| Input | Correct out of 99,998 | Accuracy |
| --- | ---: | ---: |
| Most common category | 70,723 | 70.72% |
| Sound codes | 75,108 | 75.11% |
| Spelling | 79,653 | 79.65% |
| Spelling and sound codes | 80,448 | 80.45% |

Replacing spelling with sound codes lost accuracy. Adding the codes to spelling corrected 2,580 errors and introduced 1,785, for 795 more correct predictions (0.80 percentage points). These counts give each evaluation record equal weight.

We took the historical comparison sample from the beginning of the county-ordered February 2017 Florida extract. Of 100,000 sampled records, 99,998 had both names in the prepared file. We tested three logistic regression models using the same five splits. Records with the same normalized first and last name stayed together. Each model learned the vocabulary and weights for two- and three-character sequences on its training names. The four recorded categories were Asian, Hispanic, non-Hispanic Black, and non-Hispanic White. How well the models perform on a different population remains open.

### Reproduce the comparison

Use Python 3.13 and the three-column CSV prepared from the February 2017 Florida voter file, in its original county and row order. The columns are `name_last`, `name_first`, and `race`. [Source data](https://doi.org/10.7910/DVN/UBIG3F) · [CSV preparation script](https://github.com/appeler/ethnicolr/blob/master/scripts/data-acquisition/fl_voter_reg/prepare_fl_data.py)

```sh
python -m pip install -r analysis/requirements.txt
python analysis/compare.py /path/to/fl_reg_name_race.csv.gz
```

## Historical neural-network experiment

The saved sound model reproduces its original test table exactly, matching 147,470 of 200,000 records (73.74%). The later comparison notebook resampled the same underlying file. Of its 100,000 comparison records, 60,055 had been used to fit the sound model. Its reported sound-only accuracy of 56.68% also differs from the 77.25% obtained with the shipped weights and training-time encoding on those records. The notebook imports a prediction function whose implementation and revision are absent from this repository. The held-out comparison above uses newly fitted models.

### Scripts

1. [Download FL Voter Data](scripts/01_download_fl_voter.ipynb)
2. [Prepared FL Voter Data](scripts/02_prepare_fl_voter.ipynb)
3. [LSTM Model Based on Metaphone Encoding](scripts/03_metaphone_lstm_fl_voter_name.ipynb)
4. [Comparison Between Ethnicolr and Soundnames and Naive Average of the two models](scripts/04_metaphone_lstm_fl_voter_name-evaluation.ipynb)

### Authors

Suriyan Laohaprapanon and Gaurav Sood

<!-- adjacent:start -->

## 🔗 Adjacent Repositories

- [appeler/edit_names](https://github.com/appeler/edit_names) — Predict Race and Ethnicity Based on Race/Ethnicity of "Nearest" Names
- [appeler/graphic_names](https://github.com/appeler/graphic_names) — Infer the gender of person with a particular first name using Google image search and Clarifai
- [appeler/ethnicolr](https://github.com/appeler/ethnicolr) — Canonical package for name-based race and ethnicity estimates using Census, voter-file, and Wikipedia/Wikidata models.
- [appeler/parsernaam](https://github.com/appeler/parsernaam) — AI name parsing. Predict first or last name using a DL model.
- [appeler/namesex](https://github.com/appeler/namesex) — ML name sex

_Powered by [Adjacent](https://github.com/gojiplus/adjacent)_

<!-- adjacent:end -->
