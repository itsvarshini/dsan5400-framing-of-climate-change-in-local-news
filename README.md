# DSAN5400: Coverage of Climate Change in Local News

Team Members: Naufal Alavi, Bader Alhodithi, Varshini Chellapilla


## What this is about

We wanted to see how US local news has talked about climate related stuff from 1995 to 2024. This package pulls climate related articles out of 3DLNews2 which is a huge dataset of local news and it compares five eras of coverage from 1995 to 2008, 2009 to 2014, 2015 to 2018, 2019 to 2021 and 2022 to 2024. Each era lines up with big moments in the climate conversation like Kyoto and Copenhagen and Paris and the 2019 climate strikes and the Inflation Reduction Act.

On top of that dataset we run a few different analyses. NMF topic modeling finds the main themes in the coverage and tracks how much space each one gets in each era. The actor analysis looks at who shows up in the articles and how that changes over time. That means scientists and local government and partisan politicians and activists and businesses and residents. ADD HERE (baseline keyword frequency and LDA and sentiment analysis in a sentence or two each)

Everything runs from the command line and every setting lives in a YAML file in the config folder. So you should be able to get the exact same results we did.

## How the pieces fit together

![how the package fits together](docs/architecture.png)

ADD HERE 

## Getting set up

Clone the repo and make the conda environment and activate it.

```bash
git clone https://github.com/itsvarshini/dsan5400-framing-of-climate-change-in-local-news.git
cd dsan5400-framing-of-climate-change-in-local-news
conda env create -f environment.yml
conda activate climate-discourse
```

The environment file also installs our package in editable mode which is what makes all the commands below work.

## Getting the data

None of the data lives in this repo so you'll need to grab it one of two ways.

### The quick way

ADD HERE (link to the filtered ClimateBERT dataset and how to get it into data/cleaned/climate_articles_climatebert.parquet)

### The full rebuild

If you want to redo everything from scratch start by downloading the raw archive. 3DLNews2 comes from Ariyarathne and Nwala at William & Mary and is shared through Globus. Grab 3DLNews2.zip which is around 7.8 GB and drop it into data/raw. Don't unzip it though because the pipeline reads files straight out of the zip.

Then run the extraction.

```bash
climate-discourse extract
```

This goes through the archive one state and year at a time so it doesn't eat all your memory. On a normal laptop it takes somewhere between 12 and 30 minutes. It only reads the preprocessed newspaper files and an article has to get through every one of these checks to make it into the dataset.

| check | what it looks for |
|---|---|
| did it download | response code has to be 200 |
| is it news | drops pages flagged as not news |
| date | the year has to match the file's year and if there's no date the article keeps the file's year and gets flagged as date_imputed |
| is it about climate | a keyword in the title or at least 2 keyword mentions in the text |
| length | at least 150 words |
| duplicates | same link or same first 300 characters which catches wire copies and articles that came in through both Google and Twitter |

The keywords and eras and thresholds and random seed are all in config/extraction.yaml. If you just want to try it out first you can run it on one small state with `climate-discourse extract --states VT`.

Here's what you get in data/processed when it's done.

| file | what's in it |
|---|---|
| climate_articles_full.parquet | every article that made it through |
| climate_articles.parquet | the same articles sampled down to the cap for each era |
| era_summary.csv | how many articles each era has and how many had imputed dates |
| filter_counts.csv | how many articles each check threw out |
| pipeline.log | the full log of the run |

There's also `climate-discourse fetch` which downloads a processed dataset from whatever Google Drive file is set as drive_file_id in config/extraction.yaml.

After that comes the ClimateBERT filtering. ADD HERE

## Running the analyses

Run these from the top of the repo once the filtered dataset is sitting in data/cleaned. Every command takes `--config` and `--input` and `--output` if you want to point it somewhere else. Add `--no-plots` if you only want the tables.

### Baseline keyword frequency

ADD HERE

### LDA

```bash
lda
```

LDA uses word counts to estimate topic-word distributions and article-topic mixtures. Settings and manually assigned labels for the final eight-topic run are in `config/lda.yaml`. Topic coherence is evaluated using held-out NPMI. The pipeline exports CSV tables and figures to `outputs/lda`, including `figures/lda_topics_overview.png`, which shows the six highest-ranked terms for each topic as in the presentation.

To reproduce the overview from saved results without training again:

```bash
lda --from-summary outputs/lda/topic_summary.csv
```

The overview reads ranked terms directly from the CSV and uses the configured topic labels. Recheck those labels if the corpus or model settings change.

### NMF

```bash
nmf
```

NMF takes a big table of articles by words (X) weighted with TF IDF and breaks it into two smaller ones so that X ≈ WH. W says how much each article is about each topic and H says which words make up each topic. Everything has to be zero or positive so topics can only add together. That's a big part of why they're easy to read. We rescale each article's topic weights so they add up to 1 which makes them line up with LDA's topic proportions.

NMF uses the exact same preprocessing and train and held out split and vocabulary as LDA so the two can be compared directly. The only difference is that NMF uses TF IDF weights and LDA uses raw counts.

That shared preprocessing lives in topic_modeling/preprocessing.py. It first checks that the columns are all there and the IDs are unique and the eras are valid and no text is empty. Then it decodes paywalled paragraphs that some news sites scramble with a simple cipher called ROT47. This turned out to affect around 1100 articles and was showing up as a junk topic before we caught it. Next it strips out the phrases climate change and climate crisis and climate emergency and global warming since nearly every article has them. Then it splits the articles 80/20 into training and held out sets by era with seed 5400. Last it builds the vocabulary from the training articles only. The text is lowercased and English stopwords are removed. It keeps words of 2 or more letters and two word phrases that show up in at least 10 articles but no more than 75% of them. The vocabulary is capped at 15000 terms.

The NMF settings are in config/nmf.yaml. We use 8 topics with 12 top words each and nndsvda initialization and 400 iterations. Topic labels for the charts live there too. Topics get scored with held out NPMI which checks whether a topic's top words actually show up together in articles the model never saw.

Here's what ends up in outputs/nmf.

| file | what's in it |
|---|---|
| topic_summary.csv | top words and coherence score for each topic |
| topic_prevalence_by_era.csv and topic_prevalence_by_year.csv | how much of the coverage each topic gets per era and per year |
| topic_examples.csv | the most typical article for each topic in each era |
| article_topic_weights.csv | every article's topic mix |
| figures | heatmaps by era and year plus trend lines and a coherence chart |

### Actors

```bash
actors
```

This counts how often eight kinds of actors get mentioned in every article. For each era and year it gives you the share of articles that mention each kind plus mentions per 1000 words. It also does the politicization measure from Chinn and Hart and Soroka (2020). That one compares how many articles mention Republicans or Democrats to how many mention scientists.

| who | some of the words we look for |
|---|---|
| scientists | scientists, researchers, NOAA, IPCC |
| government | mayor, city council, EPA, FEMA |
| partisan | Republicans, Democrats, GOP |
| activists | activists, Sierra Club, Sunrise Movement |
| business | company, utility, CEO, Duke Energy |
| residents | residents, homeowners, farmers |
| forecasters | National Weather Service, meteorologists |
| international | United Nations, World Bank |

All 140 terms are in config/actors.yaml. They match as whole words or phrases no matter the capitalization. Longer phrases get matched first so climate scientists only counts once. Where the categories come from and which words we left out on purpose and the limits of the approach are all written up in [docs/actor_lexicon.md](docs/actor_lexicon.md).

Here's what ends up in outputs/actors.

| file | what's in it |
|---|---|
| actors_by_era.csv and actors_by_year.csv | share of articles mentioning each kind of actor plus mentions per 1000 words |
| politicization_by_era.csv and politicization_by_year.csv | partisan and scientist shares and the ratio between them |
| article_actor_counts.csv | mention counts for every single article |
| figures | an era heatmap and yearly trends and partisan vs scientist mentions |

### Sentiment

ADD HERE

## What's where

```
config/                     settings for every command
docs/                       the architecture diagram and methods notes
src/
  climate_discourse/        extraction and data download
  preprocessing/            ADD HERE
  topic_modeling/           shared preprocessing plus LDA and NMF
  actors/                   actor analysis
  baseline/                 ADD HERE
  sentiment_analysis/       ADD HERE
tests/                      pytest tests
```

## Tests and linting

```bash
pytest
ruff check .
```

Every function and method and class has a docstring. The commands log what they're doing with Python's logging module.

## Things to keep in mind

The dataset is really climate related coverage like weather and energy and disasters. It's not just articles about climate change itself so that's how we frame the results. Online local news before about 2006 is pretty thin so the 1995 to 2008 era is mostly 2006 to 2008 in practice. The actor analysis also counts mentions and not who actually gets quoted. ADD HERE

## AI use

Used Claude to help design and write the extraction pipeline,NMF and actor analysis. ADD HERE

## References

Ariyarathne, G., & Nwala, A. C. (2024). 3DLNews: A three decade dataset of US local news articles. arXiv:2408.04716.

Chinn, S., Hart, P. S., & Soroka, S. (2020). Politicization and polarization in climate change news content, 1985 to 2017. *Science Communication, 42*(1), 112 to 129.

Anderson, A. (2017). Source influence on journalistic decisions and news coverage of climate change. *Oxford Research Encyclopedia of Climate Science*.

Gärtner, L. (2023). *Who builds the media agenda? Actors' influence over German newspaper coverage of climate change* [Doctoral dissertation, Universität Mannheim].

ADD HERE

