# DSAN5400: Coverage of Climate Change in Local News

Team Members: Naufal Alavi, Bader Alhodithi, Varshini Chellapilla

## What this is about

The goal of this project was to understand and analyze the ways in which local news media in the U.S. writes about climate change and its related topics from 1995 to 2024.

The built package extracts climate-change-related articles out of 3DLNews2 (a large, external dataset of local news articles ranging over the aforementioned 30-year period) and compares five eras of coverage defined by historical events and actions that influenced the conversation regarding and actions taken in the climate-change sphere -- 1) Early (1995 to 2008), 2) Copenhagen (2009 to 2014), 3) Paris Agreement (2015 to 2018), 4) Climate Strikes (2019 to 2021), and 5) Inflation Reduction Act (2022 to 2024).

**Note:** Everything runs from the command line and every setting lives in a YAML file in the config folder. So you should be able to get the exact same results we did.

### Topic Modeling

The project uses topic modeling methods like LDA and NMF to find the main themes in the coverage and tracks how much space each one gets in each era. The actor analysis looks at who shows up in the articles and how that changes over time. That means scientists and local government and partisan politicians and activists and businesses and residents. The keyword frequency baseline looks at how the use of specific climate related words and phrases changes over time, including terminology, urgency, conflict and climate action. LDA topic modeling discovers underlying themes without predefined categories and tracks how prominent each theme is across the five eras.

### Sentiment Analysis

The last phase of the project aims to understand the range of tone and sentiment expressed in these news articles. Two libraries were used in this process: One to find positive, neutral, and negative tones in the articles and the other, better tailored to climate-change related texts, to identify if the material talked about identifies risks, opportunities, or simply facts.

## How the pieces fit together

![how the package fits together](docs/architecture.png)

## Getting set up

Clone the repo and make the conda environment and activate it.

``` bash
git clone https://github.com/itsvarshini/dsan5400-framing-of-climate-change-in-local-news.git
cd dsan5400-framing-of-climate-change-in-local-news
conda env create -f environment.yml
conda activate climate-discourse
```

The environment file also installs our package in editable mode which is what makes all the commands below work.

## Getting the data

None of the data lives in this repo so users will need to grab it one of two ways:

### 1. The quick way

Without rerunning a full extraction pipeline, users can use the dataset that has already been prepped for analysis as below:

``` bash
sentiment-analysis download
```

### 2. The full rebuild

If you want to redo everything from scratch start by downloading the raw archive. 3DLNews2 comes from Ariyarathne and Nwala at William & Mary and is shared through Globus. Grab 3DLNews2.zip which is around 7.8 GB and drop it into data/raw. Don't unzip it though because the pipeline reads files straight out of the zip.

Then run the extraction.

``` bash
climate-discourse extract
```

This goes through the archive one state and year at a time so it doesn't eat all your memory. On a normal laptop it takes somewhere between 12 and 30 minutes. It only reads the preprocessed newspaper files and an article has to get through every one of these checks to make it into the dataset.

| check | what it looks for |
|------------------------------------|------------------------------------|
| did it download | response code has to be 200 |
| is it news | drops pages flagged as not news |
| date | the year has to match the file's year and if there's no date the article keeps the file's year and gets flagged as date_imputed |
| is it about climate | a keyword in the title or at least 2 keyword mentions in the text |
| length | at least 150 words |
| duplicates | same link or same first 300 characters which catches wire copies and articles that came in through both Google and Twitter |

The keywords and eras and thresholds and random seed are all in config/extraction.yaml. If you just want to try it out first you can run it on one small state with `climate-discourse extract --states VT`.

Here's what you get in data/processed when it's done.

| file | what's in it |
|------------------------------------|------------------------------------|
| climate_articles_full.parquet | every article that made it through |
| climate_articles.parquet | the same articles sampled down to the cap for each era |
| era_summary.csv | how many articles each era has and how many had imputed dates |
| filter_counts.csv | how many articles each check threw out |
| pipeline.log | the full log of the run |

There's also `climate-discourse fetch` which downloads a processed dataset from whatever Google Drive file is set as drive_file_id in config/extraction.yaml.

The next step is using ClimateBERT's Climate Detector model to detect whether a given article in the dataset contains information related to climate change or not, regardless of the keywords present.

``` bash
preprocessing                       # Keep all rows, with label and probability columns
preprocessing --only-climate        # Write only rows with probability >= 0.5
```

The output file produced will be `data/cleaned/climate_articles_full_cleaned.parquet`.

## Running the analyses

Run these from the top of the repo once the filtered dataset is sitting in data/cleaned. Every command takes `--config` and `--input` and `--output` if you want to point it somewhere else. Add `--no-plots` if you only want the tables.

### Baseline keyword frequency

``` bash
baseline --input data/cleaned/climate_articles_climatebert.parquet
```

The keyword frequency baseline gives us a simple and interpretable starting point for analyzing how climate coverage has changed over time. Unlike the topic modeling methods, it uses predefined groups of keywords and phrases to measure changes in specific aspects of climate discourse.

There are two main measures that we use. The first is mentions per 1000 words, which is the total number of keyword mentions divided by the total number of words and multiplied by 1000. This allows us to compare eras without being affected as much by differences in the number or length of articles. The second is article prevalence, which is the percentage of articles that mention a particular keyword or at least one keyword from a category.

| category    | some of the words and phrases we look for          |
|-------------|----------------------------------------------------|
| terminology | climate change, global warming, climate crisis     |
| intensity   | urgent, immediate, catastrophic, unprecedented     |
| conflict    | debate, controversy, disagreement, opposition      |
| impact      | damage, flooding, drought, extreme weather         |
| action      | mitigation, adaptation, regulation, climate action |
| science     | scientific evidence, researchers, scientists       |
| ambiguity   | uncertainty, doubt, skepticism                     |
| short_term  | immediate, today, short term, near future          |
| local       | local community, residents, local government       |

All the keywords are in `config/baseline.yaml`. They are matched as whole words or phrases regardless of capitalization. The analysis is done at both the individual keyword and category level, and the results are grouped by year and era.

The default category for the individual keyword plots is terminology. If you want to generate plots for another category, such as intensity, run:

``` bash
baseline --input data/cleaned/climate_articles_climatebert.parquet --category intensity
```

Here's what ends up in `outputs/baseline`.

| file | what's in it |
|------------------------------------|------------------------------------|
| article_keyword_counts.csv | keyword counts and normalized frequencies for every article |
| keyword_by_era.csv and keyword_by_year.csv | frequency and article prevalence for individual keywords |
| category_by_era.csv and category_by_year.csv | frequency and article prevalence for keyword categories |
| figures | keyword trends, bar charts and category heatmaps |

The baseline serves as a reference for the topic modeling methods. While it captures changes in predefined vocabulary, LDA and NMF allow us to explore broader themes that may not have been included in our keyword dictionary.

### LDA

``` bash
lda --input data/cleaned/climate_articles_climatebert.parquet
```

Latent Dirichlet Allocation (LDA) is an unsupervised probabilistic topic modeling method that assumes each article is a mixture of different topics and each topic is a probability distribution over words. Rather than assigning each article to a single topic, LDA gives each article a set of topic weights that add up to 1.

Unlike the keyword baseline, LDA discovers underlying themes directly from the data without predefined keyword categories. We then manually interpret and label the topics based on their highest ranked words.

LDA uses the shared preprocessing described in the NMF section below. We use CountVectorizer to represent articles using raw word counts, as opposed to the TF IDF weights used by NMF. The vocabulary is built from the training articles only, and the articles are split into an 80/20 training and held out set by era using seed 5400.

The LDA settings are in config/lda.yaml. We use 8 topics with 12 top words each, batch learning and a maximum of 25 iterations. The manually assigned topic labels are also stored in the configuration file.

We evaluate topic coherence using held out Normalized Pointwise Mutual Information (NPMI), which measures how often the top words of a topic occur together relative to how often we would expect them to occur together by chance. Higher scores generally indicate more coherent topics.

To examine changes over time, we calculate the average topic weight across articles for each year and era. This allows us to compare the relative prominence of different themes across the five eras.

Here's what ends up in outputs/lda.

| file | what's in it |
|------------------------------------|------------------------------------|
| topic_summary.csv | top words, topic labels and coherence scores |
| topic_prevalence_by_era.csv and topic_prevalence_by_year.csv | average topic weights for each era and year |
| topic_examples.csv | representative articles for each topic in each era |
| article_topic_weights.csv | every modeled article's topic distribution |
| modeling_coverage.csv | number of modeled and excluded articles across eras |
| figures | heatmaps by era and year, trend lines, coherence chart and topic overview |

The topic overview used in our presentation shows the six highest ranked terms for each topic alongside our manually assigned labels. This is automatically generated as figures/lda_topics_overview.png when running the LDA pipeline.

To reproduce the overview from saved results without training again:

``` bash
lda --from-summary outputs/lda/topic_summary.csv
```

The overview reads ranked terms directly from the CSV and uses the configured topic labels. These labels should be reviewed if the corpus or model settings change.

### NMF

``` bash
nmf
```

NMF takes a big table of articles by words (X) weighted with TF IDF and breaks it into two smaller ones so that X ≈ WH. W says how much each article is about each topic and H says which words make up each topic. Everything has to be zero or positive so topics can only add together. That's a big part of why they're easy to read. We rescale each article's topic weights so they add up to 1 which makes them line up with LDA's topic proportions.

NMF uses the exact same preprocessing and train and held out split and vocabulary as LDA so the two can be compared directly. The only difference is that NMF uses TF IDF weights and LDA uses raw counts.

That shared preprocessing lives in topic_modeling/preprocessing.py. It first checks that the columns are all there and the IDs are unique and the eras are valid and no text is empty. Then it decodes paywalled paragraphs that some news sites scramble with a simple cipher called ROT47. This turned out to affect around 1100 articles and was showing up as a junk topic before we caught it. Next it strips out the phrases climate change and climate crisis and climate emergency and global warming since nearly every article has them. Then it splits the articles 80/20 into training and held out sets by era with seed 5400. Last it builds the vocabulary from the training articles only. The text is lowercased and English stopwords are removed. It keeps words of 2 or more letters and two word phrases that show up in at least 10 articles but no more than 75% of them. The vocabulary is capped at 15000 terms.

The NMF settings are in config/nmf.yaml. We use 8 topics with 12 top words each and nndsvda initialization and 400 iterations. Topic labels for the charts live there too. Topics get scored with held out NPMI which checks whether a topic's top words actually show up together in articles the model never saw.

Here's what ends up in outputs/nmf.

| file | what's in it |
|------------------------------------|------------------------------------|
| topic_summary.csv | top words and coherence score for each topic |
| topic_prevalence_by_era.csv and topic_prevalence_by_year.csv | how much of the coverage each topic gets per era and per year |
| topic_examples.csv | the most typical article for each topic in each era |
| article_topic_weights.csv | every article's topic mix |
| figures | heatmaps by era and year plus trend lines and a coherence chart |

### Actors

``` bash
actors
```

This counts how often eight kinds of actors get mentioned in every article. For each era and year it gives you the share of articles that mention each kind plus mentions per 1000 words. It also does the politicization measure from Chinn and Hart and Soroka (2020). That one compares how many articles mention Republicans or Democrats to how many mention scientists.

| who           | some of the words we look for            |
|---------------|------------------------------------------|
| scientists    | scientists, researchers, NOAA, IPCC      |
| government    | mayor, city council, EPA, FEMA           |
| partisan      | Republicans, Democrats, GOP              |
| activists     | activists, Sierra Club, Sunrise Movement |
| business      | company, utility, CEO, Duke Energy       |
| residents     | residents, homeowners, farmers           |
| forecasters   | National Weather Service, meteorologists |
| international | United Nations, World Bank               |

All 140 terms are in config/actors.yaml. They match as whole words or phrases no matter the capitalization. Longer phrases get matched first so climate scientists only counts once. Where the categories come from and which words we left out on purpose and the limits of the approach are all written up in [docs/actor_lexicon.md](docs/actor_lexicon.md).

Here's what ends up in outputs/actors.

| file | what's in it |
|------------------------------------|------------------------------------|
| actors_by_era.csv and actors_by_year.csv | share of articles mentioning each kind of actor plus mentions per 1000 words |
| politicization_by_era.csv and politicization_by_year.csv | partisan and scientist shares and the ratio between them |
| article_actor_counts.csv | mention counts for every single article |
| figures | an era heatmap and yearly trends and partisan vs scientist mentions |

### Sentiment Analysis

First, clean the text for sentiment analysis by using the following commands. Aggressive text clean involves removal of stopwords, punctuation, etc.

``` bash
sentiment-analysis clean
sentiment-analysis clean --aggressive    # If aggressive text cleaning preferred. Not recommended with BERT Sentiment Analysis method.
```

In this project, sentiment analysis is conducted using two different tools:

1\) VADER: Trained on Twitter data and built for usage with social media datasets, it is sensitive to intensity and polarity in texts. Outputs a score that reflects the proportion of the text that expresses a Positive, Negative and Neutral sentiment. These three numbers will add up to 1. The output also includes a Compound Score that is a “normalized, weighted composite scores” between -1 and 1 of the scores of each word in the text.

2\) ClimateBert Sentiment Analysis: A fine-tuned BERT model adapted for climate-related paragraphs in corporate disclosures, this model might be better suited to the often neutral-toned and information-heavy texts of news articles. Outputs a label for each text – Risk, Opportunity, and Neutral – and a confidence score for each.

``` bash
sentiment-analysis analysis
```

Visualizations for the sentiment analysis of the provided text involves analytics perspectives on the relationship between sentiments and time, sentiments and geography, and sentiments and volume of texts.

``` bash
sentiment-analysis viz                            # Visuals for both models
sentiment-analysis viz --model vader              # Visuals for only one model (select "vader" or "bert")
sentiment-analysis viz --maps                     # Visuals should include interactive Plotly maps
sentiment-analysis viz --output-dir figures/      # Write visuals output directly to your chosen output directory (ex: "figures/")
```

The outputs of the sentiment analysis package are:

| file | what's in it |
|------------------------------------|------------------------------------|
| climate_articles_full_cleaned_2.parquet | cleaned and sentiment analyzed data |
| results/figures | folder containing output visuals |

## What's where

```         
config/                     settings for every command
docs/                       the architecture diagram and methods notes
src/
  climate_discourse/        extraction and data download
  preprocessing/            climateBERT detection
  topic_modeling/           shared preprocessing plus LDA and NMF
  actors/                   actor analysis
  baseline/                 keyword frequency and prevalence analysis
  sentiment_analysis/       sentiment analysis via VADER and climateBERT-sentiment-analysis 
tests/                      pytest tests
```

## Tests and linting

``` bash
pytest
ruff check .
```

Every function and method and class has a docstring. The commands log what they're doing with Python's logging module.

## Things to keep in mind

The dataset is really climate related coverage like weather and energy and disasters. It's not just articles about climate change itself so that's how we frame the results. Online local news before about 2006 is pretty thin so the 1995 to 2008 era is mostly 2006 to 2008 in practice. The actor analysis also counts mentions and not who actually gets quoted.

The keyword baseline counts words and phrases but doesn't look at the context they're used in. Some keywords also overlap or belong to more than one category. LDA and NMF find topics based on which words tend to appear together but not every topic necessarily represents a meaningful theme. For example, some of our LDA topics picked up general language and leftover webpage content. The topic weights are also relative so a topic losing weight over time doesn't necessarily mean there's less coverage of it.

## AI use

Used Claude to help design and write the extraction pipeline,NMF and actor analysis, and debugging and streamlining of sentiment analysis pipeline.

Used ChatGPT to assist with the development and implementation of the Keyword frequency baseline and LDA topic modeling pipeline, including debugging and testing.

## References

Ariyarathne, G., & Nwala, A. C. (2024). 3DLNews: A three decade dataset of US local news articles. arXiv:2408.04716.

Chinn, S., Hart, P. S., & Soroka, S. (2020). Politicization and polarization in climate change news content, 1985 to 2017. *Science Communication, 42*(1), 112 to 129.

Anderson, A. (2017). Source influence on journalistic decisions and news coverage of climate change. *Oxford Research Encyclopedia of Climate Science*.

Gärtner, L. (2023). *Who builds the media agenda? Actors' influence over German newspaper coverage of climate change* \[Doctoral dissertation, Universität Mannheim\].

Blei, David, et al. “Latent Dirichlet Allocation.” Journal of Machine Learning Research, vol. 3, no. 993–1022, 2003, pp. 993–1022, www.jmlr.org/papers/volume3/blei03a/blei03a.pdf. Accessed 6 Dec. 2026. 
