# Where our actor word lists come from

This is the backstory for the word lists in config/actors.yaml. We use them to figure out what kinds of actors show up in climate related US local news across our five eras from 1995 to 2008 and 2009 to 2014 and 2015 to 2018 and 2019 to 2021 and 2022 to 2024.

## What we're actually measuring

For each era we look at the share of articles that mention each kind of actor at least once. We also look at how many mentions there are per 1000 words. On top of that we do the politicians v scientists comparison from Chinn and Hart and Soroka (2020). One thing to be clear about is that we're counting mentions and not who gets quoted. If an article says "the mayor" it counts toward government whether the mayor actually said anything or not.

## Where the categories come from

The biggest influence is Chinn and Hart and Soroka (2020) "Politicization and Polarization in Climate Change News Content 1985 to 2017" in *Science Communication* 42(1) pages 112 to 129 (https://doi.org/10.1177/1075547019900290). They looked at about 62000 climate articles from 11 major US newspapers. They measured politicization by counting how often Republicans and Democrats and scientists came up. What they found was that scientists got mentioned more than politicians in the 1980s and 1990s and then that flipped in the 2000s. Our partisan and scientists categories copy that measure so we can see if local news looks the same.

The rest of the categories come from Anderson (2017) "Source Influence on Journalistic Decisions and News Coverage of Climate Change" in the *Oxford Research Encyclopedia of Climate Science* (https://doi.org/10.1093/acrefore/9780190228620.013.356). It's a review of who competes for a voice in climate news. It names scientists and government and industry and environmental groups and regular citizens and more recently celebrities. That's where our scientists and government and business and activists and residents categories come from. We skipped celebrities since they barely show up in local news.

We also leaned on Gärtner (2023) "Who Builds the Media Agenda? Actors' Influence over German Newspaper Coverage of Climate Change" which is a doctoral dissertation from Universität Mannheim (https://madoc.bib.uni-mannheim.de/64336/). It tracks 960 different actors across more than 40000 newspaper articles with automated text analysis. That shows tracking actors with word lists is a legit method at the same scale as our dataset of 40768 articles.

On top of those we added two categories of our own that make sense for local climate coverage. Forecasters are kept separate from scientists because the National Weather Service is in basically every weather forecast. If we counted it as science the scientist numbers would mostly just track how many forecasts are in the data. International covers groups like the United Nations and the World Bank.

The categories are based on that research but the actual word lists are our own. We built them from the job titles and roles for each kind of actor plus the main organizations and agencies that stand for them. Then we cut words that kept matching the wrong things.

## The categories and their words

Words match as whole words or phrases no matter the capitalization. For example, mayor matches Mayor and MAYOR but not mayoral. We use custom word boundaries so things ending in punctuation like U.N. still match properly.

| who | words |
|---|---|
| scientists | scientist, scientists, researcher, researchers, climatologist, climatologists, climate scientist, climate scientists, ecologist, ecologists, hydrologist, hydrologists, geologist, geologists, oceanographer, oceanographers, glaciologist, glaciologists, professor, professors, peer reviewed, NOAA, NASA, IPCC, National Academy of Sciences, USGS, Geological Survey, research center, laboratory |
| government | mayor, governor, county commissioner, commissioners, city council, council member, councilman, councilwoman, legislator, legislators, lawmaker, lawmakers, legislature, senator, congressman, congresswoman, Congress, state officials, city officials, county officials, federal officials, EPA, Environmental Protection Agency, FEMA, Department of Energy, Department of the Interior, Forest Service, Bureau of Land Management, Army Corps of Engineers, public utility commission |
| partisan | Republican, Republicans, Democrat, Democrats, Democratic Party, GOP |
| activists | activist, activists, environmentalist, environmentalists, environmental group, environmental groups, advocacy group, advocacy groups, advocates, protesters, demonstrators, Sierra Club, Greenpeace, Sunrise Movement, Extinction Rebellion, 350.org, Nature Conservancy, Audubon Society, Earthjustice, Natural Resources Defense Council, Environmental Defense Fund, Citizens' Climate Lobby, Union of Concerned Scientists |
| business | company, companies, corporation, corporations, industry, utility, utilities, CEO, executive, executives, developer, developers, investors, shareholders, chamber of commerce, oil company, oil companies, coal company, ExxonMobil, Exxon, Chevron, Duke Energy, Dominion Energy, PG&E, Xcel Energy |
| residents | resident, residents, homeowner, homeowners, farmer, farmers, rancher, ranchers, neighbor, neighbors, citizen, citizens, taxpayers, landowners, locals |
| forecasters | National Weather Service, weather service, meteorologist, meteorologists, forecaster, forecasters |
| international | United Nations, U.N., World Bank, World Meteorological Organization, European Union, World Health Organization |

## Words we left out on purpose

| word | why we dropped it |
|---|---|
| UN | matches way too much random text so we only use United Nations and U.N. |
| Rep. and representative | too vague, think sales representative or representative sample |
| business and community | too general and they'd match almost every article |
| study and studies | not actors and social studies kept pulling in school articles |
| parents | school stories would blow up the residents numbers |
| protest | that's an event and not an actor and protesters and demonstrators already cover it |
| Paris Agreement signatories | nobody actually writes it that way |
| celebrities | barely show up in local news |

## Things to keep in mind

The biggest limit is that a mention isn't a voice. The word lists can't tell if an actor is being quoted or paraphrased or just brought up. Some words also have other meanings. Developer could be a software developer and industry could be any industry at all. A hand check of a random sample of matches would be the way to get a real accuracy number for each category. The dataset is also climate related coverage filtered with ClimateBERT and not just articles about climate change. So the results are really about who shows up in local coverage of things like weather and energy and water and disasters. Last thing is that around 1100 paywalled articles were scrambled with ROT47. We decode them before counting so they're counted properly but their ClimateBERT scores were worked out on the scrambled text.