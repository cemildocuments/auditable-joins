# Data sources and preparation

`download_data.py` retrieves the eight benchmark originals from their source repositories and checks their byte counts and SHA-256 values against `data/source_manifest.json`. `prepare_data.py` converts them to integer sets and checks every output against `data/prepared_manifest.json`. These manifests identify the exact source snapshots used in the experiments, retrieved on 1 December 2026. The software's MIT license covers project code; each dataset retains the terms listed below.

## Reproduce the inputs

Install the project requirements, then run:

```sh
python download_data.py
python prepare_data.py
```

The defaults are `data/raw` for source archives and `data/prepared` for processed sets. Alternative locations can be supplied with `--raw-dir` and `--out-dir`. Downloads use four threads by default; `--workers 1` gives sequential downloads. Existing originals are checked before reuse. A checksum mismatch stops the operation.

Both programs accept `--datasets retail accidents kosarak pumsb enron kos nips online_retail`, with all eight selected by default. Existing files can be checked without conversion:

```sh
python download_data.py --verify-only
python prepare_data.py --verify-only
```

The observed preparation environment used NumPy 1.26.3 and openpyxl 3.1.2. Set files use ASCII integer tokens, a single space between tokens, and LF line endings. The manifest records record counts, vocabulary sizes, size distributions, duplicate-set counts, and output SHA-256 values. Online Retail also produces `online_retail_vocabulary.json`, mapping stock codes to the integer identifiers used in the baskets.

## Collections

Counts below describe the complete processed files. The workload-preparation driver applies the declared record caps with sampling seed `20261201`, preserves source order, and constructs distinct-record controls after subset selection.

| Collection | Records | Tokens | Mean set size | Source archive |
|---|---:|---:|---:|---|
| Retail | 88,162 | 16,470 | 10.306 | [retail.dat.gz](https://fimi.uantwerpen.be/data/retail.dat.gz) |
| Accidents | 340,183 | 468 | 33.808 | [accidents.dat.gz](https://fimi.uantwerpen.be/data/accidents.dat.gz) |
| Kosarak | 990,002 | 41,270 | 8.100 | [kosarak.dat.gz](https://fimi.uantwerpen.be/data/kosarak.dat.gz) |
| Pumsb | 49,046 | 2,113 | 74.000 | [pumsb.dat.gz](https://fimi.uantwerpen.be/data/pumsb.dat.gz) |
| Enron | 39,861 | 28,099 | 93.084 | [docword.enron.txt.gz](https://archive.ics.uci.edu/ml/machine-learning-databases/bag-of-words/docword.enron.txt.gz) |
| KOS | 3,430 | 6,906 | 102.962 | [docword.kos.txt.gz](https://archive.ics.uci.edu/ml/machine-learning-databases/bag-of-words/docword.kos.txt.gz) |
| NIPS | 1,500 | 12,375 | 497.544 | [docword.nips.txt.gz](https://archive.ics.uci.edu/ml/machine-learning-databases/bag-of-words/docword.nips.txt.gz) |
| Online Retail | 19,773 | 3,900 | 26.160 | [online_retail.zip](https://archive.ics.uci.edu/static/public/352/online+retail.zip) |

Retail contains Belgian shopping baskets; Accidents contains Belgian traffic-accident records; Kosarak contains anonymized clickstreams contributed by Ferenc Bodon. Pumsb is Roberto Bayardo's transactional representation of PUMS census person records; its construction is described in [Bayardo's original paper](https://www.bayardo.org/ps/sigmod98.pdf). The three text collections are the UCI representations of email messages, blog posts, and scientific papers. Online Retail contains UK online-sales line items grouped into invoice baskets.

## Exact transformations

- **Retail, Accidents, Kosarak, Pumsb:** Read each line as a transaction; remove repeated tokens within the transaction; sort integer tokens numerically; omit empty transactions; preserve source row order and repeated transactions.
- **Enron, KOS, NIPS:** Read the UCI sparse `(document, word, count)` triples; retain each word identifier whose count is positive; discard word counts; sort identifiers numerically; omit empty documents; preserve document order and repeated documents. Vocabulary counts in the table count identifiers actually present, rather than unused identifiers declared in source headers.
- **Online Retail:** Read `Online Retail.xlsx` with `data_only=True`; convert invoice and stock identifiers with Python `str`; discard invoices beginning with `C`; require numeric, strictly positive quantity and unit price; retain stock codes matching the complete regular expression `[0-9]{5}[A-Za-z]*`; group retained stock codes by invoice and collapse repeated codes. Assign integers starting at zero to the lexicographically sorted stock codes. Emit invoices in lexicographic order, with their integer tokens numerically sorted. Preserve identical baskets from different invoices.

The Online Retail filters retain 527,725 of 541,909 line items. In evaluation order they exclude 9,288 cancellation lines, 2,517 lines failing the quantity/price condition, and 2,379 lines failing the stock-code condition. This produces 19,773 baskets and 3,900 stock codes. Preparation uses source content and fixed rules, independently of any similarity threshold or measured join result.

## Attribution and dataset terms

**Retail.** The [source terms](https://fimi.uantwerpen.be/data/retail.pdf) allow use with acknowledgment of the prescribed paper and delivery of the first-submission and final publication texts to Tom Brijs's research group, accompanied by the publication date and title, for tracking. The source says approval is unnecessary when its conditions are met. The prescribed reference is:

Tom Brijs, Gilbert Swinnen, Koen Vanhoof, and Geert Wets. “Using Association Rules for Product Assortment Decisions: A Case Study.” *Proceedings of the Fifth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1999, pp. 254–260.

**Accidents.** The [source terms](https://fimi.uantwerpen.be/data/accidents.pdf) likewise require acknowledgment and provision of first-submission and final publication texts to Karolien Geurts's research group, with the publication date and title, for tracking. The prescribed reference is:

Karolien Geurts, Geert Wets, Tom Brijs, and Koen Vanhoof. “Profiling High Frequency Accident Locations Using Association Rules.” *Electronic Proceedings of the 82nd Annual Meeting of the Transportation Research Board*, 2003, 18 pages. [Institutional publication record](https://documentserver.uhasselt.be/handle/1942/7016).

**Kosarak and Pumsb.** Credit Ferenc Bodon for Kosarak and Roberto Bayardo for Pumsb, together with the [FIMI Dataset Repository](https://fimi.uantwerpen.be/data/). That repository identifies these contributors but states no explicit dataset license for the two files. Their source terms govern use of those data.

**Enron, KOS, and NIPS.** The [UCI Bag of Words record](https://archive.ics.uci.edu/dataset/164/bag+of+words) identifies a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Credit the dataset, retain the license link, and identify the set conversion described above. Cite:

David Newman. *Bag of Words* [Dataset]. UCI Machine Learning Repository, 2008. [DOI: 10.24432/C5ZG6P](https://doi.org/10.24432/C5ZG6P).

**Online Retail.** The [UCI Online Retail record](https://archive.ics.uci.edu/dataset/352/online+retail) identifies a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Credit the dataset, retain the license link, and identify the filtering and basket construction above. Cite:

Daqing Chen. *Online Retail* [Dataset]. UCI Machine Learning Repository, 2015. [DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33).
