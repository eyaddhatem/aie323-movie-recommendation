"""Builds report/AIE323_Project5_Code_Explanation_EN.pdf: a cell-by-cell explanation of AIE323_Project5_Full.ipynb.
For every cell of the notebook it shows the code (or the start of it), what the cell does step by step, and how the cell
is used in the rest of the project (which later cells, files, the app or the tests depend on it).
Run from the repository root:   python report/build_code_explanation.py      (needs reportlab)."""
import json, os, re, textwrap
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "AIE323_Project5_Full.ipynb")
OUT = os.path.join(ROOT, "report", "AIE323_Project5_Code_Explanation_EN.pdf")
BLUE = colors.HexColor("#1f3a5f"); GREEN = colors.HexColor("#2e6b3a"); GREY = colors.HexColor("#f3f5f8")

body = ParagraphStyle("b", fontName="Helvetica", fontSize=9.4, leading=12.6, spaceAfter=4)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10)
h0 = ParagraphStyle("h0", fontName="Helvetica-Bold", fontSize=20, leading=25, alignment=TA_CENTER, spaceAfter=8, textColor=BLUE)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=BLUE, spaceBefore=6, spaceAfter=6)
cellh = ParagraphStyle("ch", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=colors.white)
lab = ParagraphStyle("lab", parent=body, fontName="Helvetica-Bold", textColor=GREEN, spaceBefore=3, spaceAfter=2)
code = ParagraphStyle("code", fontName="Courier", fontSize=7.1, leading=8.6, leftIndent=4, backColor=GREY,
                      borderColor=colors.HexColor("#c9d1db"), borderWidth=0.5, borderPadding=4, spaceBefore=4, spaceAfter=8)
P = lambda t, s=body: Paragraph(t, s)


def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=12) for t in items], bulletType="bullet", bulletFontSize=6, leftIndent=12,
                        spaceAfter=3)


# ---------------------------------------------------------------------------------------------------------------------
# Explanations. Code cells: title, what (one paragraph), steps (list), usage (list). Markdown cells: title, what, usage.
# ---------------------------------------------------------------------------------------------------------------------
X = {}

# ---------------- Part 0: setup ----------------
X[0] = dict(title="Notebook title and table of contents",
    what="The first cell of the notebook. It names the project (AIE323 Data Mining, Project 5: Movie Recommendation &amp; Audience "
         "Mining), says the notebook is complete on its own (Runtime &gt; Run all on a fresh Colab runtime, about 8 to 12 minutes) "
         "and lists the five parts: Part 0 setup, Part 1 EDA, Part 2 models and evaluation, Part 3 clustering and bonus, Part 4 "
         "insights.",
    usage="Orientation only. Use it to find a part quickly and to tell the examiner how to run the notebook.")
X[1] = dict(title="Setup instructions",
    what="Explains that no files have to be uploaded: the next cell downloads the MovieLens data and the cells after it write the "
         "project's Python modules into <b>src/</b>. Only libraries Colab already has are used (numpy, pandas, scipy, scikit-learn, "
         "matplotlib, seaborn).",
    usage="Tells the reader why the notebook is reproducible on any machine without installing anything.")
X[2] = dict(title="Create folders and download the MovieLens data",
    what="Prepares the working folders and downloads the dataset once.",
    steps=["<b>os.makedirs</b> creates <b>data/</b>, <b>src/</b>, <b>results/</b> and <b>figures/</b> if they do not exist "
           "(exist_ok=True means no error on a second run).",
           "If <b>data/ratings.csv</b> is missing, it downloads <b>ml-latest-small.zip</b> from the public GroupLens URL with "
           "<b>urllib.request.urlopen</b> (120 s timeout) and opens the zip in memory with <b>zipfile.ZipFile(io.BytesIO(...))</b>.",
           "It copies only the three files the project needs, <b>ratings.csv</b>, <b>movies.csv</b> and <b>tags.csv</b>, into data/.",
           "Prints the content of data/ so you can see the download worked."],
    usage=["Every later cell reads from data/ (EDA, models, clustering, the app engine and the tests).",
           "results/ and figures/ are where every later cell saves its numbers (JSON/CSV) and plots (PNG). The report, slides and "
           "the app read those saved files, so all documents show the same numbers."])
X[3] = dict(title="src/recsys.py: the core recommender library (written with %%writefile)",
    what="The magic <b>%%writefile src/recsys.py</b> does not run the code; it saves the cell as a Python file so that the notebook, "
         "the Streamlit app and the unit tests all import exactly the same code. It contains data loading, the leakage-safe "
         "split, the user-item matrix, the five models and the evaluation metrics.",
    steps=["<b>load(path)</b>: reads ratings.csv and movies.csv, extracts the release <b>year</b> from the title with a regular "
           "expression (the 4 digits in brackets at the end), and turns the genre string 'Action|Comedy' into a Python list "
           "(<b>genre_list</b>); '(no genres listed)' becomes an empty list.",
           "<b>split_per_user(r, test_frac=0.2, val_frac=0.1, seed=42)</b>: for every user separately it shuffles their ratings "
           "with a fixed random seed and puts 20% in test, 10% in validation and the rest (70%) in train. Doing it per user "
           "guarantees every user keeps training ratings, so every test user can get recommendations.",
           "<b>Index</b>: maps the real userId / movieId values to row / column numbers 0..n-1 (dictionaries <b>u</b>, <b>i</b>) "
           "and back (arrays <b>uinv</b>, <b>iinv</b>).",
           "<b>matrix(df, ix)</b>: builds the user x movie rating matrix as a SciPy <b>CSR sparse matrix</b> (only the 1.7% filled "
           "cells are stored).",
           "<b>Popularity</b>: non-personalised baseline. Score of a movie = damped (Bayesian) mean "
           "(n*mean + m*mu)/(n + m) with m = 10, so a movie with 1 rating of 5 stars does not beat a movie with 300 ratings of 4.3.",
           "<b>ItemCF</b> (item-based collaborative filtering): subtracts each movie's damped mean from its ratings (mean-centring), "
           "computes cosine similarity between movies, multiplies it by co/(co + shrink) where co = number of users who rated both "
           "(shrinkage: similarities based on few common users are pulled toward 0), keeps only positive similarities and only "
           "the top-k neighbours of each movie. Because 9,724 x 9,724 is large it works in chunks of 1,000 movies and stores the "
           "result as a sparse matrix <b>S</b>. <b>user_scores</b> predicts a movie as mu_i + sum(sim * (r_j - mu_j)) / "
           "(sum|sim| + lam). <b>lam</b> is the damping term: with little neighbour evidence the prediction stays near the mean.",
           "<b>UserCF</b> (user-based CF): mean-centres each user's ratings by the user's own mean, computes cosine similarity "
           "between users, applies the same co-rating shrinkage, and predicts from the top-k most similar users. "
           "<b>scores_from_ratings</b> \"folds in\" a new user who is not in the matrix (for example a visitor of the app) using "
           "the same formula; <b>exclude_user</b> stops a known user from being its own neighbour.",
           "<b>Content</b> (genre content baseline): each movie becomes a TF-IDF-weighted multi-hot genre vector; a user profile is "
           "the sum of the vectors of the movies they rated, weighted by (rating - user mean), so liked genres count positive and "
           "disliked genres negative. The score of a movie is the dot product movie vector x profile.",
           "<b>rating_metrics</b>: for every test user, predicts the held-out movies, clips predictions to 0.5..5 and returns "
           "<b>RMSE</b> and <b>MAE</b>.",
           "<b>ranking_metrics</b>: for every test user it scores all movies, removes movies the user already rated in train and "
           "movies with fewer than <b>min_count</b> = 10 training ratings (candidate pool), takes the top K = 10 and compares "
           "with the test movies rated 4 or more (relevant). It returns <b>Precision@10</b>, <b>Recall@10</b>, <b>NDCG@10</b> "
           "(rewards hits near the top, DCG / ideal DCG) and <b>coverage</b> (share of the candidate pool that appears in any "
           "top-10), plus the lists themselves (used for diversity).",
           "<b>SVDModel</b>: biased matrix factorisation. It removes the global mean, damped item biases <b>bi</b> and damped "
           "user biases <b>bu</b>, then runs truncated SVD (<b>scipy.sparse.linalg.svds</b>) with n latent factors on the "
           "residual. Prediction = mu + bi + bu + P[u] . Q[i]."],
    usage=["Imported by Part 1 (load), Part 2 (all models and metrics), Part 3 (load, split), by <b>src/engine.py</b> (the app) "
           "and by the tests. It is the single source of truth for the maths of the project.",
           "This is the cell to know best for the discussion: split = leakage control; centring = user/item bias; shrinkage and "
           "lam = handling sparsity and the long tail; ranking_metrics = how we judge top-10 lists."])

# ---------------- Part 1: EDA ----------------
X[4] = dict(title="Part 1 header: dataset choice",
    what="Starts Part 1 (data understanding and EDA). It describes MovieLens ml-latest-small: 100,836 ratings, 610 users, "
         "9,724 rated movies (9,742 in the catalog), half-star ratings from 0.5 to 5, genres and tags; and justifies the choice: "
         "every user has at least 20 ratings, the data is small enough for similarity models and free hosting, yet 98.3% sparse.",
    usage="Answers the examiner's question \"why this dataset?\".")
X[5] = dict(title="Imports and loading the data for EDA",
    what="Loads everything the EDA cells need.",
    steps=["<b>sys.path.insert(0, 'src')</b> lets Python import our own module recsys.py.",
           "Imports numpy, pandas, matplotlib and seaborn and sets a clean plot style.",
           "<b>r, m = load('data')</b>: r = ratings table, m = movies table (with year and genre_list); <b>t</b> = tags table.",
           "Converts the Unix <b>timestamp</b> to a date (<b>dt</b>) and a calendar <b>year</b> for the time analysis.",
           "Prints the column types and the shapes of the three tables."],
    usage="The variables r, m and t are used by every EDA cell below (cells 7 to 42).")
X[6] = dict(title="Section 1 heading: quality checks", what="Heading for the data-quality checks.", usage="Structure only.")
X[7] = dict(title="Data quality checks: missing values, duplicates, missing genres",
    what="Five one-line checks printed as counts.",
    steps=["Missing values in the ratings table (<b>isna().sum()</b>): 0.",
           "Duplicate (userId, movieId) pairs (<b>duplicated</b>): 0, so no user rated the same movie twice.",
           "Movies with '(no genres listed)': 34.",
           "Catalog movies never rated (catalog size minus number of distinct rated movies): 18.",
           "Movies whose title has no year that can be parsed."],
    usage=["Justifies the 'Data preparation' table (cell 45): nothing has to be imputed or dropped.",
           "The 18 never-rated movies are the item cold-start case discussed in Part 2."])
X[8] = dict(title="Interpretation of the quality checks",
    what="Explains that there are no missing ratings and no duplicates, that the 34 genre-less movies keep an empty genre vector, "
         "and that the 18 unrated movies are an item cold-start case. Cleaning is done by checking and documenting, not by "
         "dropping data.", usage="Use these sentences when asked how you handled missing values and duplicates.")
X[9] = dict(title="Section 2 heading: rating distribution", what="Heading.", usage="Structure only.")
X[10] = dict(title="Plot: rating distribution (figure 01)",
    what="Draws two plots of the rating column.",
    steps=["<b>value_counts().sort_index()</b> counts how many times each rating (0.5, 1.0 ... 5.0) occurs; a bar chart shows it.",
           "A boxplot shows median, quartiles and outliers of the ratings.",
           "Saves the figure as <b>figures/01_rating_distribution.png</b> and prints <b>describe()</b> (mean, std, quartiles)."],
    usage=["Shows the mean is 3.50 and 4.0 is the most common rating: this is why ratings of 4 or more are used as the "
           "'relevant' threshold in ranking_metrics (rel=4.0).", "The figure is used in the report and slides."])
X[11] = dict(title="Interpretation of the rating distribution",
    what="Mean 3.50, median 3.5, std 1.04, 4.0 is most common (26,818), ratings are skewed positive (people rate what they chose to "
         "watch). Consequences: always predicting about 3.5 is a strong RMSE baseline; 48.2% of ratings are 4+, a sensible "
         "relevance threshold.", usage="Justifies rel = 4.0 in the ranking metrics.")
X[12] = dict(title="Section 3 heading: user activity", what="Heading.", usage="Structure only.")
X[13] = dict(title="Plot: ratings per user, normal and log scale (figure 02)",
    what="Measures how active users are.",
    steps=["<b>uc = r.groupby('userId').size()</b>: number of ratings of every user.",
           "Two histograms: raw counts and log10 counts (the log scale makes the long tail readable).",
           "Prints summary statistics and the share of all ratings given by the top 10% of users (61 users): 47.7%."],
    usage=["Shows a few heavy users dominate, so ranking metrics are averaged per user (not per rating) in ranking_metrics.",
           "<b>uc</b> is reused in cell 39."])
X[14] = dict(title="Interpretation of user activity",
    what="Users rate from 20 to 2,698 movies, median 70.5, mean 165; the top 10% give 47.7% of the ratings. CF learns mostly from "
         "heavy users and light users have little data, so evaluation is per user.", usage="Discussion answer for 'long tail of users'.")
X[15] = dict(title="Interpretation of outliers",
    what="12 users (2%) have more than 1,000 ratings and hold 18.4% of all ratings; 10 users have a mean below 2.5 and 14 above 4.5; "
         "no rating is outside 0.5 to 5. All rows are kept because they are real behaviour; they are handled by mean-centring, "
         "per-user metrics, and the outlier-sensitivity check in the error analysis (cell 70).",
    usage="Answers 'what did you do with outliers?'. The numbers come from the next cell.")
X[16] = dict(title="Outlier analysis: heavy users and extreme raters",
    what="Prints the numbers used in the outlier interpretation. No row is removed.",
    steps=["<b>n_per_user</b>: ratings per user sorted from most to least; <b>u_mean</b>: mean rating of each user.",
           "Counts users with more than 1,000 ratings and their share of all ratings.",
           "Share of the heaviest user and of the 6 heaviest users (top 1%).",
           "Counts harsh raters (mean &lt; 2.5) and generous raters (mean &gt; 4.5) and the range of user means.",
           "Checks there are no invalid rating values outside 0.5 to 5."],
    usage="Evidence for the outlier decision in the preparation table (cell 45) and for the sensitivity test in cell 70.")
X[17] = dict(title="Section 4 heading: movie popularity", what="Heading.", usage="Structure only.")
X[18] = dict(title="Plot: ratings per movie and cumulative share (figure 03)",
    what="Measures the movie long tail.",
    steps=["<b>mc</b>: number of ratings of every movie. Left plot: histogram with a log y-axis.",
           "Right plot: sort movies from most to least rated and draw the cumulative % of ratings against the % of movies "
           "(a Lorenz-style curve).",
           "Prints how many movies have exactly 1 rating, fewer than 5, the median and the maximum, and the share of ratings "
           "taken by the top 1% of movies."],
    usage=["Median movie has only 3 ratings and 62% have fewer than 5: this is why ItemCF uses shrinkage, Popularity uses a "
           "damped mean and ranking uses a candidate pool of movies with at least 10 ratings (min_count=10)."])
X[19] = dict(title="Interpretation of movie popularity",
    what="Classic long tail: median 3 ratings, 3,446 movies (35%) rated once, 6,074 (62%) fewer than five; the top 1% of movies take "
         "15.7% of ratings. Item similarities for rare movies are unreliable, hence shrinkage.", usage="Discussion answer for 'long tail'.")
X[20] = dict(title="Section 5 heading: sparsity", what="Heading.", usage="Structure only.")
X[21] = dict(title="Sparsity of the user-item matrix (figure 04)",
    what="Computes sparsity = 1 - (number of ratings) / (users x movies) = 0.9830 and draws observed vs missing cells on a log "
         "scale.",
    usage=["98.3% of cells are empty: the reason recsys.py stores the matrix as a CSR sparse matrix and the central difficulty "
           "of the project.", "The assistant (cell 74) recomputes this number when asked 'how sparse is the data?'."])
X[22] = dict(title="Interpretation of sparsity",
    what="98.30% of the 610 x 9,724 matrix is empty. It is stored as a sparse matrix, and every prediction is an extrapolation from "
         "very few overlaps, which is why several model families are compared.", usage="Discussion answer.")
X[23] = dict(title="Section 6 heading: user and item bias", what="Heading.", usage="Structure only.")
X[24] = dict(title="Plot: mean rating per user and per movie (figure 05)",
    what="Shows rater bias and item bias.",
    steps=["<b>um</b>: mean rating of every user; <b>mm</b>: mean and count of every movie.",
           "Histogram of user means, and histogram of movie means for movies with at least 20 ratings (to avoid noisy means).",
           "Prints min, max and std of user means."],
    usage=["User means range from about 1.3 to 5.0: this is why UserCF subtracts each user's mean before computing similarity "
           "(mean-centring) and why SVD has user and item bias terms.", "<b>um</b> and <b>mm</b> are reused in cells 27, 33, 39."])
X[25] = dict(title="Interpretation of bias",
    what="User means run from 1.28 to 5.0 (std 0.48). Without centring, a generous and a harsh user with the same taste would look "
         "different. Movie means are also spread out, so item bias exists and is modelled in SVD and ItemCF.",
    usage="Explains mean-centring.")
X[26] = dict(title="Section 7 heading: popularity vs quality", what="Heading.", usage="Structure only.")
X[27] = dict(title="Plot: movie popularity vs mean rating (figure 06)",
    what="Scatter plot of log10(number of ratings) against mean rating for every movie, and the Pearson correlation (raw count and "
         "log count).",
    usage="The correlation is weak (0.13) and movies with 1 rating have extreme means, so a raw mean is a bad ranking signal; "
          "this justifies the damped mean in the Popularity model.")
X[28] = dict(title="Interpretation of popularity vs quality",
    what="Weak correlation (r = 0.13); one-rating movies have noisy means, movies with 100+ ratings sit in a narrow band "
         "(mean 3.82). So we use a Bayesian (damped) mean.", usage="Discussion answer for 'why damped mean?'.")
X[29] = dict(title="Section 8 heading: genres", what="Heading.", usage="Structure only.")
X[30] = dict(title="Plot: ratings and mean rating per genre (figure 07)",
    what="Genre analysis.",
    steps=["Joins ratings with movie genres and <b>explode</b>s the genre list, so a rating of an 'Action|Sci-Fi' movie counts "
           "once for each genre. Result <b>g</b> (one row per rating per genre).",
           "<b>gs</b>: number of ratings and mean rating per genre; two horizontal bar charts.",
           "Prints the top genres and how many genres movies have (1 to 10)."],
    usage=["<b>g</b> is reused in cell 39 to build each user's genre shares (the same idea is used as clustering features in "
           "cell 78). <b>gs.index</b> gives the genre order for cell 42.",
           "Movies have several genres, so a multi-hot vector is the right representation (Content model)."])
X[31] = dict(title="Interpretation of genres",
    what="Drama, Comedy and Action dominate. Film-Noir, Documentary and War are rated highest; Horror, Comedy and Children lowest. "
         "Niche genres have a self-selected audience.", usage="The assistant answers 'which genre has the highest rating?' with "
         "the same computation.")
X[32] = dict(title="Section 9 heading: time", what="Heading.", usage="Structure only.")
X[33] = dict(title="Plot: ratings and mean rating per calendar year (figure 08)",
    what="Groups ratings by the year they were given: count and mean per year (two plots). Also prints the correlation between a "
         "movie's release year and its mean rating, and how many movies were released per decade.",
    usage="No clean time trend, so time is not used as a feature and the split is random per user (a temporal split is listed as "
          "Limitation 1 and Future work 1).")
X[34] = dict(title="Interpretation of time",
    what="Activity is bursty (10,061 ratings in 2000, only 507 in 1998); yearly means fluctuate 3.31 to 3.88 without trend; newer "
         "releases are slightly lower rated (r = -0.11).", usage="Justifies the random per-user split.")
X[35] = dict(title="Section 10 heading: tags", what="Heading.", usage="Structure only.")
X[36] = dict(title="Plot: most common tags (figure 09)",
    what="Lower-cases the tags, counts them, prints how many tag rows, users and movies there are, and plots the 12 most common "
         "tags.",
    usage="Shows tags are too sparse (58 users) to be a model feature, so they are only future work.")
X[37] = dict(title="Interpretation of tags",
    what="3,683 tag rows from 58 users on 1,572 movies; the top tag 'in netflix queue' is a to-do marker, not content. Tags are not "
         "used as features.", usage="Answers 'why not use tags?'.")
X[38] = dict(title="Section 11 heading: activity and taste", what="Heading.", usage="Structure only.")
X[39] = dict(title="Plot: user activity vs generosity, and genre correlations (figure 10)",
    what="Two analyses in one cell.",
    steps=["Scatter of log10(ratings by user) against the user's mean rating, and their correlation (-0.16: heavy raters are a "
           "little harsher).",
           "<b>gu</b>: for every user, the share of their ratings in each genre (rows sum to 1).",
           "<b>gu.corr()</b>: correlation between genres across users; the upper triangle is stacked and sorted to print the 3 most "
           "negative and 3 most positive genre pairs (e.g. Animation-Children +0.80, Adventure-Drama -0.66)."],
    usage="Users specialise in groups of genres, which is the structure exploited by clustering users on genre shares in Part 3.")
X[40] = dict(title="Interpretation of activity and taste",
    what="Activity and generosity are weakly negatively related (r = -0.16). Genre shares are structured (Animation with Children "
         "0.80; Adventure vs Drama -0.66): users specialise.", usage="Motivates the Part 3 clustering.")
X[41] = dict(title="Section 12 heading: genre co-occurrence", what="Heading.", usage="Structure only.")
X[42] = dict(title="Heatmap: genre co-occurrence (figure 11)",
    what="Builds a multi-hot movie x genre table <b>mh</b> (1 if the movie has the genre). <b>mh.T @ mh</b> gives, for every pair "
         "of genres, how many movies have both. It is drawn as a heatmap of log counts, and the 5 most frequent pairs are printed.",
    usage="Genres overlap a lot (Drama+Comedy 1,013 movies), so a genre-only content model blurs movies; this predicts the weak "
          "Content results in Part 2.")
X[43] = dict(title="Interpretation of co-occurrence",
    what="Most common pairs: Drama-Comedy (1,013), Drama-Romance (934), Comedy-Romance (884), Drama-Thriller (832). A genre profile "
         "is coarse, so the content model should rank below CF.", usage="Discussion answer.")
X[44] = dict(title="Summary of EDA findings that drive the design",
    what="Five bullets that link EDA to model design: positive skew and long tails -&gt; per-user evaluation, damped means, "
         "shrinkage; user/item bias -&gt; mean-centring; 98.3% sparsity -&gt; cold start is the main limitation; genres informative "
         "but coarse; no time trend -&gt; random per-user split.", usage="A ready answer for 'how did EDA influence your model?'.")
X[45] = dict(title="Data preparation and feature engineering decisions (table)",
    what="A table with one row per preparation step (missing values, duplicates, outliers, encoding of genres, scaling, leakage, "
         "etc.): what was done and the evidence for it from the EDA cells.",
    usage="Covers the project requirement on data preparation; each row points back to an EDA cell above.")

# ---------------- Part 2: models ----------------
X[46] = dict(title="Part 2 header: leakage control",
    what="Starts Part 2. Explains the 70/10/20 per-user split (seed 42), that all means, similarities and profiles are computed "
         "from training rows only, that hyperparameters are chosen on validation, and that the final models are refit on "
         "train+val and the test split is opened exactly once.", usage="The key answer to 'how did you avoid data leakage?'.")
X[47] = dict(title="Split the data and check there is no leakage",
    what="Creates the three splits used by all of Part 2.",
    steps=["<b>from recsys import *</b> imports every model and metric.",
           "<b>tr, va, te = split_per_user(r)</b>: 70,579 train, 10,093 validation, 20,164 test rows.",
           "<b>ix = Index(...)</b> over all users and movies (only an id-to-position map, no rating information, so no leakage).",
           "<b>trva</b> = train + validation, used for the final refit.",
           "Two <b>assert</b> statements check that no (user, movie) pair appears in two splits; if one did, the notebook would stop."],
    usage="tr, va, te, trva and ix are used by every cell up to 70. The same split function is tested in tests/test_project.py.")
X[48] = dict(title="Split sizes and model list",
    what="Gives the split sizes, defines 'relevant' (test rating 4 or more) and the candidate pool (movies with 10+ training "
         "ratings not rated by the user in train), and lists the five models: Popularity, UserCF, ItemCF, SVD (10 factors) "
         "and Content (genre).", usage="Definitions you must know for the discussion.")
X[49] = dict(title="Tune UserCF on validation (k and shrinkage)",
    what="A small grid search for UserCF.",
    steps=["Tries four settings (k neighbours, shrink): (80, 25), (120, 25), (120, 10), (200, 25).",
           "Each model is fitted on <b>train only</b> and scored with RMSE/MAE on <b>validation</b>.",
           "Prints the table and saves it to <b>results/usercf_tune.json</b>."],
    usage="Chooses k = 120, shrink = 10, used for UserCF in the final test (cell 63), the error analysis, and the app engine.")
X[50] = dict(title="Interpretation of UserCF tuning",
    what="k=200/shrink 25 and k=120/shrink 10 are within 0.001 RMSE, so k=120, shrink 10 is chosen (cheaper, equally accurate).",
    usage="Explains the chosen UserCF settings.")
X[51] = dict(title="Heading: extra tuning grids for ItemCF and SVD",
    what="Says ItemCF and SVD get their own validation grids, changing one setting at a time; the test split stays closed.",
    usage="Structure.")
X[52] = dict(title="Tune ItemCF neighbours k",
    what="Fits ItemCF on train with k = 50, 100, 200, 300, 500 (shrink fixed at 25) and records validation RMSE/MAE; saves "
         "<b>results/itemcf_tune_k.json</b>.",
    usage="Result: RMSE keeps falling with k (0.8516 at k=500). The project keeps k = 300 and reports this honestly "
          "(cell 57, Limitations, Future work). <b>tune_k</b> is plotted in cell 56.")
X[53] = dict(title="Tune ItemCF shrinkage",
    what="Fits ItemCF with k = 300 and shrink = 5, 10, 25, 50, 100; saves <b>results/itemcf_tune_shrink.json</b>.",
    usage="Shows shrinkage barely matters (range 0.004 RMSE), so shrink = 25 is kept. <b>tune_sh</b> is plotted in cell 56.")
X[54] = dict(title="Tune SVD number of latent factors",
    what="Fits SVDModel with 2, 5, 10, 20, 30, 50 factors; for each it records validation RMSE, MAE (rating_metrics) and NDCG@10 "
         "and coverage (ranking_metrics). Saves <b>results/svd_tune.json</b>.",
    usage="10 factors is the best RMSE (0.8585) and on the NDCG plateau, so <b>SVDModel(10)</b> is used in the final test. Also "
          "referred to in the PCA comparison (cell 84).")
X[55] = dict(title="Tune ItemCF ranking damping lam",
    what="Fits ItemCF once (k=300, shrink=25) and only changes <b>mdl.lam</b> (0, 0.5, 1.5, 3, 8): because lam only enters the "
         "prediction formula, no refit is needed. For each value it computes rating metrics and ranking metrics on validation and "
         "saves <b>results/lam_item.json</b>.",
    usage="NDCG rises from 0.015 (lam 0) to about 0.058 (lam 1.5 to 3) while RMSE gets worse, so ItemCF uses lam 0 for rating and "
          "1.5 for ranking (cell 63 and RANK_LAM in the app engine).")
X[56] = dict(title="Figure of all extra tuning grids (figure 17)",
    what="Four subplots: ItemCF RMSE vs k, ItemCF RMSE vs shrinkage (log x-axis), SVD RMSE and NDCG vs factors (two y-axes with "
         "<b>twinx</b>), and ItemCF validation NDCG vs lam. Saved as figures/17_tuning_itemcf_svd.png.",
    usage="Visual evidence for the tuning choices; used in the report.")
X[57] = dict(title="Interpretation of the extra tuning grids",
    what="Gives the exact validation numbers for each grid and the decision taken: ItemCF k=300 (not the optimum, stated openly), "
         "shrink 25, SVD 10 factors, ItemCF lam 0 for rating and 1.5 for ranking.", usage="Discussion answers on tuning.")
X[58] = dict(title="Finding: ranking by raw predicted rating fails",
    what="Explains that ranking by the raw predicted rating gives NDCG@10 of about 0.001: rare movies get extreme predictions (a 5.0 "
         "from two similar users) and flood the top 10. Fix: damp the prediction toward the user mean by neighbour support (lam) "
         "and require at least 10 training ratings for candidates.", usage="One of the five main insights.")
X[59] = dict(title="UserCF damping grid and plot (figure 14)",
    what="Fits UserCF (k=120, shrink=10) once and changes lam over 0, 1, 3, 8; records validation RMSE, MAE and all ranking "
         "metrics; saves <b>results/lam_user.json</b> and draws RMSE vs lam and NDCG vs lam.",
    usage="Gives the final UserCF settings: lam = 1 for rating prediction (best RMSE) and lam = 3 for ranking (NDCG 0.116 vs 0.005). "
          "RANK_LAM['UserCF'] = 3 in the app engine comes from here.")
X[60] = dict(title="Candidate-pool check",
    what="Compares three UserCF ranking setups on validation: no damping and no minimum count, damping only (lam 3), and minimum "
         "count only (10 ratings). Saves <b>results/candidate_pool_check.json</b>.",
    usage="Shows that the 10-rating minimum alone does not fix ranking; damping is what matters (Insight 2).")
X[61] = dict(title="Interpretation of damping",
    what="lam = 0 gives NDCG 0.005, lam = 3 gives 0.116 (24x). RMSE is best at lam = 1. Rating accuracy and ranking quality are "
         "different objectives and are tuned separately.", usage="Discussion answer.")
X[62] = dict(title="Heading: final held-out test", what="Heading: models are refit on train+val and the test split is opened once.",
    usage="Structure.")
X[63] = dict(title="FINAL held-out test of the five models",
    what="The most important evaluation cell. Each model is refit on train+val with the settings chosen on validation and "
         "scored once on test.",
    steps=["Builds a boolean movie x genre matrix <b>G</b> and a function <b>diversity(lists)</b>: for each top-10 list it computes "
           "the Jaccard similarity of genres between every pair of movies; diversity = 1 - average pairwise similarity "
           "(1 = all movies have different genres).",
           "<b>save_run</b> combines RMSE, MAE, the ranking metrics and diversity, prints them and writes "
           "<b>results/test_&lt;model&gt;.json</b>.",
           "<b>Popularity</b>: same damped score for every user.",
           "<b>Content</b>: its raw score is not on the star scale, so a scale factor <b>a</b> is fitted on <b>validation</b> by "
           "least squares (a = sum(x*y)/sum(x*x), where y = rating - user mean). Then the model is refit on train+val and the rating "
           "prediction is user mean + a * score, clipped to 0.5..5.",
           "<b>SVD</b> with 10 factors.",
           "<b>ItemCF</b> (k=300, shrink=25): lam = 0 for RMSE/MAE, then lam = 1.5 for ranking.",
           "<b>UserCF</b> (k=120, shrink=10): lam = 1 for RMSE/MAE, then lam = 3 for ranking."],
    usage=["Creates results/test_*.json, the source of every headline number in the report, slides, app and assistant.",
           "Results: ItemCF best RMSE 0.866; UserCF best NDCG@10 0.195."])
X[64] = dict(title="Results table and comparison plot (figure 15)",
    what="Reads the five test_*.json files into one table, renames the columns (Precision@10, Recall@10, NDCG@10, Coverage, "
         "Diversity), prints it, saves <b>results/test_summary.csv</b> and draws three bar charts: RMSE, NDCG@10, coverage and "
         "diversity.",
    usage="The final results table of the project (README, report, slides).")
X[65] = dict(title="Interpretation of the test results",
    what="ItemCF best for rating prediction (RMSE 0.866), UserCF clearly best for ranking (NDCG@10 0.195, about 2x popularity), "
         "best RMSE is not best ranking; UserCF covers 8.8% of the catalog vs 2.0% for popularity; the genre model covers 81% but "
         "its lists are genre-homogeneous; with one split and 597 users, differences of 0.01 NDCG are not reliable.",
    usage="Main results to memorise.")
X[66] = dict(title="Cold-start, diversity and popularity bias discussion",
    what="New user: no neighbours, so the app uses popularity until 3 ratings, then UserCF. New item: no CF score, only content "
         "can place it. Sparse users: unstable neighbours. The 10-rating minimum is itself a cold-start policy. Popularity has 2% "
         "coverage; personalisation broadens exposure but all models still favour popular movies.",
    usage="Covers the project requirement on cold start and diversity.")
X[67] = dict(title="Heading: error analysis", what="Explains that test errors are split by user activity, movie popularity and "
         "genre, using the same final models (nothing re-tuned).", usage="Structure.")
X[68] = dict(title="Error analysis: RMSE by user activity, movie popularity and genre",
    what="Finds where each model fails.",
    steps=["Fits the final UserCF, ItemCF, SVD and Popularity on train+val (rating-mode settings).",
           "For every model and every test user it predicts the test movies and stores one row per prediction in table <b>E</b> "
           "(model, user, movie, true rating, error).",
           "Adds user activity (<b>u_n</b>) and movie popularity (<b>i_n</b>) counted on train+val only (no test information), "
           "and the squared error <b>se</b>.",
           "<b>pd.cut</b> puts users into groups 20-50, 51-100, 101-250, &gt;250 ratings and movies into 0-4, 5-19, 20-99, 100+.",
           "RMSE per group = sqrt(mean(se)) per group and model; also the number of users / rows in each group.",
           "By genre: explodes genres and keeps genres with at least 1,000 test ratings.",
           "Saves error_by_user_activity.csv, error_by_movie_popularity.csv, error_by_genre.csv."],
    usage="E, ucnt, mods and pv are reused in cells 69 and 70. Results support Insight 3 (long tail and light users).")
X[69] = dict(title="Plot of the error analysis (figure 18)",
    what="Three bar charts: test RMSE by user activity, by movie popularity and by genre, for the four models.",
    usage="Used in the report and slides.")
X[70] = dict(title="Ranking by user activity and outlier sensitivity",
    what="Two extra checks.",
    steps=["Switches UserCF to ranking mode (lam = 3) and computes NDCG@10 and Recall@10 separately for each user-activity group "
           "(for UserCF and Popularity); saves results/ranking_by_user_activity.csv.",
           "Outlier sensitivity: compares pooled test RMSE, the mean of per-user RMSE, and pooled RMSE without the heaviest 1% of "
           "users (7 users); saves results/rmse_outlier_sensitivity.csv."],
    usage="Shows UserCF beats popularity in every group, and that removing heavy users does not change the model order "
          "(proof that keeping outliers is safe).")
X[71] = dict(title="Interpretation of the error analysis",
    what="Light users (20-50 ratings) have RMSE 0.92-0.94 vs 0.84-0.86 for heavy users; rare movies (&lt;5 ratings) 0.99-1.05 vs "
         "0.78-0.82 for popular ones; Horror is hardest, Crime easiest; UserCF beats popularity in every activity group; removing "
         "the 7 heaviest users raises RMSE slightly but keeps the model order.", usage="Discussion answers on error analysis.")

# ---------------- Part 3 ----------------
X[72] = dict(title="Part 3 header: clustering and bonus",
    what="Starts Part 3: user clustering on genre taste and the evidence for the bonus features. Says the next cells write the app "
         "engine and the assistant code.", usage="Structure.")
X[73] = dict(title="src/engine.py: the engine behind the web app (written with %%writefile)",
    what="Saves the module the Streamlit app uses. It fits the real models once on all ratings and offers recommendations, similar "
         "movies, title search, audience-group placement, explanations and the What-If simulator.",
    steps=["<b>RANK_LAM</b> = {'ItemCF': 1.5, 'UserCF': 3.0}: the ranking damping values tuned in cells 55 and 59.",
           "<b>Engine.__init__</b>: loads the data, builds the Index, fits Popularity, ItemCF (k=300, shrink=25), UserCF (k=120, "
           "shrink=10) and Content on all ratings, and prepares look-up tables (titles, genres, years, rating counts and means).",
           "<b>scores(model, ratings, ...)</b>: raw scores of every movie for a rating profile {movieId: rating}. For UserCF it "
           "temporarily changes k and lam and uses scores_from_ratings (fold-in of the visitor); try/finally restores the settings.",
           "<b>recommend(...)</b>: the top-n list shown in the app. Optional <b>popularity_weight</b> blends the model's rank with "
           "the popularity rank; the mask removes movies already rated, movies with fewer than min_count ratings and (optionally) "
           "movies outside the chosen genres. Returns a table with title, genres, number of ratings, average rating and rank.",
           "<b>similar(movie_id)</b>: the top ItemCF neighbours of a movie (used by the assistant's 'similar to' answer).",
           "<b>find_movie(text)</b>: title search: substring match sorted by popularity, otherwise fuzzy match with difflib.",
           "<b>closest_cluster(ratings)</b>: places a visitor in an audience group: computes the visitor's genre shares and picks "
           "the nearest k-means centre, using the same standard deviations (z-score) that k-means used (files written in cell 80).",
           "<b>genre_mix</b>: counts genres in a list of movies (charts in the app).",
           "<b>_explain</b>: why a movie was recommended: which of the user's rated movies contribute most (sim x (rating - mean)).",
           "<b>_whatif</b>: runs the real model twice, original profile/settings vs modified, and returns both lists, a comparison "
           "table (new, dropped, up, down, same) and the overlap (Jaccard) of the two top-10 lists."],
    usage=["Imported by app/app.py (all tabs), by the Assistant (cell 74), by cells 86 and 92 and by the tests.",
           "This is what makes the deployed app use the same models and settings as the evaluated notebook."])
X[74] = dict(title="src/assistant.py: the grounded data-mining assistant (bonus 1)",
    what="Saves a rule-based assistant that answers questions about the project. Every number is computed from data/ or read from "
         "results/ at answer time, never typed by hand, and each answer returns (text, evidence) where evidence names the source.",
    steps=["<b>OTHER_MODELS</b>: patterns for models the project did not train (neural network, random forest, XGBoost, ALS...), "
           "so the assistant says 'this project did not train ...' instead of giving a wrong number.",
           "<b>__init__</b>: loads all results/test_*.json into a table, the cluster profiles and centroids, computes the genre lift "
           "per cluster exactly like the notebook, and gives the four clusters readable names.",
           "<b>answer(q)</b>: lower-cases the question and goes through <b>routes()</b>, a list of (regular expression, handler) "
           "pairs; the first pattern that matches decides the handler. No match -&gt; an honest 'I can only answer from this "
           "project's data' reply with evidence 'no matching intent'.",
           "Handlers: <b>overview</b> (size and sparsity), <b>rating_dist</b>, <b>genre</b> (highest, lowest, most rated, or a named "
           "genre), <b>most_rated</b>, <b>best</b> (best/worst movies with at least N ratings), <b>years</b>, <b>cold</b> (movies "
           "with fewer than N ratings), <b>models</b> (metrics of one or all models, best model for a metric), <b>movie_info</b> "
           "(statistics of a named movie), <b>cluster</b> (all clusters, one cluster, or which cluster likes a genre), "
           "<b>similar</b> (ItemCF neighbours of a movie), <b>recommend_me</b> (live UserCF list from the user's ratings).",
           "<b>engine_root</b>: finds the project folder so the results files can be read."],
    usage=["Used by the 'Data-mining assistant' tab of the app, by the Gemini bot (cell 76) and checked by tests in "
           "tests/test_project.py. Demonstrated in cell 86."])
X[75] = dict(title="Bonus: Gemini assistant bot (explanation)",
    what="Explains the chat bot: each question goes to the grounded assistant first; Gemini only rewrites the verified answer "
         "using a facts sheet; every number in Gemini's reply is checked; without a key the verified answer is used; tests use a "
         "fake Gemini.", usage="Read before cell 76.")
X[76] = dict(title="src/gemini_bot.py: Gemini chat bot with a number check (written with %%writefile)",
    what="Saves the module that turns the verified assistant answer into a conversational reply with Google Gemini, without "
         "letting Gemini invent results.",
    steps=["<b>DEFAULT_MODEL</b> and <b>FALLBACK_MODELS</b>: the Gemini model names tried in order.",
           "<b>ARABIC_INTENTS</b> and <b>to_english_intent</b>: regular expressions map an Arabic question (e.g. 'which model is "
           "best?') to the English question the assistant understands. Gemini then replies in Arabic.",
           "<b>FACT_QUESTIONS</b> and <b>facts()</b>: a fixed list of questions whose verified answers form the 'facts sheet' "
           "Gemini is allowed to use.",
           "<b>SYSTEM_PROMPT</b>: strict rules: use only the facts, never invent or recompute numbers, say clearly when the facts "
           "do not cover a question.",
           "<b>small_talk_reply</b>: greetings and 'what can you do?' get a built-in help text (no numbers, no Gemini call).",
           "<b>extract_numbers</b> and <b>ungrounded_numbers</b>: find every number in Gemini's reply and accept it only if a number "
           "in the facts rounds to it (0.1952 may be written 0.195) or it is a small count 0-10.",
           "<b>build_request</b>: builds the JSON sent to Gemini: system prompt, last 6 turns of history, facts, verified answer, "
           "the user's ratings and the question. The API key is sent only in the HTTP header.",
           "<b>_call</b>: calls the API; a busy model (503/429) is retried once and then the next model is tried; 404 (model not "
           "found) goes to the next model; a bad key (400/401/403) stops immediately.",
           "<b>_requests_transport</b> / <b>_browser_transport</b>: send the HTTP request with the requests library, or with the "
           "browser's XMLHttpRequest when the app runs in the browser (Pyodide on the static Hugging Face Space).",
           "<b>reply(question)</b>: the main entry point: verified answer -&gt; greeting check -&gt; no key? return verified answer -&gt; "
           "call Gemini -&gt; if any number is ungrounded, discard Gemini and show the verified answer with a note; otherwise show "
           "Gemini's text. Also flags a rejected key so the app stops calling Gemini."],
    usage="Used by the chat tab of the app. Demonstrated in cell 89 and tested by 12 tests in tests/test_gemini_bot.py (cell 97).")
X[77] = dict(title="Check that the test result files exist",
    what="Lists the results/test_*.json files written by the final-evaluation cell (63).",
    usage="The assistant reads these files, so this confirms it will have data to answer from.")
X[78] = dict(title="Clustering: features and choice of k (figure 16)",
    what="Builds the user features and compares numbers of clusters.",
    steps=["Imports KMeans, AgglomerativeClustering (Ward), PCA and silhouette_score from scikit-learn, reloads the data and the "
           "same split.",
           "Features: for every user, the share of their <b>train+validation</b> ratings in each of the 19 genres (<b>share</b>, "
           "rows sum to 1). Test rows are not used.",
           "<b>X</b> = z-score standardisation (subtract the mean, divide by the std of each genre) so every genre has equal "
           "weight in the distance.",
           "For k = 2..8 it runs k-means (n_init=10, random_state=0) and Ward hierarchical clustering, and records the silhouette "
           "of both and the k-means inertia. Saves results/cluster_k.json.",
           "Plots silhouette vs k and the inertia 'elbow' curve."],
    usage="share and X are used in cells 80 and 83. Silhouette is low everywhere (about 0.12); k = 4 is chosen for "
          "interpretability, and k-means beats Ward.")
X[79] = dict(title="Interpretation of the choice of k",
    what="Silhouette is low everywhere (0.12 at k=4), so taste groups overlap. k=4 is used because k=2 only separates broad from "
         "narrow viewers; Ward scored lower than k-means at every k. Stated as a limitation.", usage="Discussion answer.")
X[80] = dict(title="Final k-means with k = 4, profiles and plots (figures 12, 13)",
    what="Builds the four audience segments.",
    steps=["k-means with K = 4 (n_init=20, random_state=0); labels saved to <b>results/user_clusters.csv</b>.",
           "<b>prof</b>: average genre shares of each cluster (the centres, saved to <b>results/cluster_centroids.csv</b>); "
           "<b>lift</b> = cluster share / overall share (lift 2 means the cluster watches that genre twice as much as average).",
           "<b>results/cluster_scaler.csv</b>: mean and std of each feature, so the app can place a new user in the same "
           "standardised space.",
           "Per-cluster statistics: number of users, median number of ratings, mean rating; plus the 4 genres with the highest "
           "lift. Saved to <b>results/cluster_profiles.csv</b>.",
           "2-D PCA scatter of users coloured by cluster, and a lift heatmap."],
    usage="The CSV files are read by the app (closest_cluster, insights tab) and by the assistant (cluster answers). A test checks "
          "that the app reproduces these k-means labels.")
X[81] = dict(title="The four audience segments",
    what="0: classic / film-noir and documentary (131 users, highest mean rating 3.71); 1: romance and feel-good (154); 2: action, "
         "sci-fi and thriller (236, largest); 3: family, animation and fantasy (89).", usage="Memorise these four groups.")
X[82] = dict(title="Heading: PCA dimension comparison",
    what="Asks whether all 19 genre features are needed: PCA on the standardised features, k-means (k=4) in the reduced space, "
         "compared with the full-feature clustering.", usage="Structure.")
X[83] = dict(title="PCA before clustering vs all 19 features (figure 19)",
    what="Tests feature reduction.",
    steps=["<b>full_lab</b>: k-means labels on all 19 features (the reference).",
           "PCA on all components gives the cumulative explained variance <b>cum</b>.",
           "For d = 2, 3, 5, 8, 10 and 19 components: project X to d dimensions, run k-means (k=4), and record the variance kept, "
           "the silhouette in the reduced space, the silhouette in the full space, and the <b>adjusted Rand index</b> (ARI: 1 = "
           "same clusters as the full model, 0 = random agreement).",
           "Prints how many components keep 80% and 90% of the variance; saves results/pca_dimension_comparison.csv; plots the "
           "cumulative variance and the ARI."],
    usage="Shows no sharp elbow (9 components for 80%) and unstable segments with few components, so the full 19 features are "
          "kept (Insight 4).")
X[84] = dict(title="Interpretation of the PCA comparison",
    what="2 components keep 42.9% of variance, 9 are needed for 80%. ARI vs the full clustering is 0.43 (2 comps), 0.81 (3), 0.82 "
         "(5), 0.49 (8), 0.92 (10). Higher silhouette in fewer dimensions is an artefact, not better clusters. Keep 19 features; "
         "same lesson as SVD (10 factors enough).", usage="Discussion answer on dimensionality reduction.")
X[85] = dict(title="Bonus 1: grounded assistant",
    what="Explains that the assistant is rule-based retrieval over the project's own result files, never calls an external model, "
         "and ends each answer with an Evidence line. Three verified questions follow.", usage="Structure / bonus requirement.")
X[86] = dict(title="Run the assistant on four questions",
    what="Creates the Engine (fits the app models) and the Assistant, then asks four questions (best NDCG@10, RMSE of ItemCF, the "
         "clusters, the highest-rated genre) and prints each answer with its evidence.",
    usage="Proves the bonus requirement '3+ verified questions'. <b>e</b> and <b>A</b> are reused in cells 89 and 92.")
X[87] = dict(title="Verification of the assistant answers",
    what="Checks the answers against the files: UserCF NDCG@10 0.195 in test_UserCF.json, ItemCF RMSE 0.866 in test_ItemCF.json, "
         "k = 4 clusters in cluster_profiles.csv; the live app gives the same numbers.", usage="Evidence for the bonus.")
X[88] = dict(title="Gemini bot checks (explanation)",
    what="Explains the chat bot flow and that the next cell runs the checks without a real key by replacing Gemini with a fixed "
         "reply, so the result is reproducible.", usage="Structure.")
X[89] = dict(title="Demonstrate the Gemini bot without a key",
    what="Two demonstrations.",
    steps=["<b>GeminiBot(A)</b> without a key: two Arabic questions ('tell me the best movie', 'which model is best?') are "
           "mapped to English intents with to_english_intent and answered by the verified assistant.",
           "<b>fixed_reply(text)</b>: a fake transport function that returns a fixed text in the same JSON shape as the Gemini "
           "API, so no network or key is needed.",
           "Two fake Gemini replies: one copies the true number (0.195) and is shown (source = gemini); one invents a number "
           "(0.31) and is rejected, so the verified answer is shown with a note."],
    usage="Proves the number-check safety mechanism works.")
X[90] = dict(title="Verification of the Gemini bot",
    what="Both Arabic questions reach verified answers (Shawshank Redemption 4.43; UserCF NDCG@10 0.195); the copied number is "
         "accepted and the invented one rejected; the live app gave matching Arabic answers.", usage="Evidence.")
X[91] = dict(title="Heading: Bonus 2, What-If simulator", what="Heading.", usage="Structure.")
X[92] = dict(title="Run three What-If scenarios",
    what="Runs the simulator on a sci-fi fan profile.",
    steps=["<b>nm</b>: title -&gt; movieId map. <b>base</b>: a profile with The Matrix 5, Star Wars IV 5, Blade Runner 4.5, "
           "Alien 4.5, Terminator 4.5.",
           "Scenario A: add Finding Nemo, Toy Story and Shrek at 5 stars. Scenario B: change The Matrix to 1 star. Scenario C: no "
           "rating change, but k = 10 neighbours and popularity weight 0.7.",
           "<b>e.whatif('UserCF', ...)</b> runs the real model on the original and the modified input; prints the overlap of the "
           "two top-10 lists and the first 5 titles of each.",
           "Saves everything to <b>results/whatif_scenarios.json</b>."],
    usage="Proves the bonus requirement (3 scenarios, original vs modified). The same function powers the What-If tab of the app.")
X[93] = dict(title="Interpretation of the What-If scenarios",
    what="A: 82% of the top 10 unchanged; B: only 25% unchanged (one rating in a small profile has a big effect); C: 67% "
         "unchanged. These are model predictions for a hypothetical profile, not causal effects.", usage="Discussion answer.")
X[94] = dict(title="Bonus 3 heading: unit tests and deployed app",
    what="Says the next cells write the two test files (project tests and Gemini bot tests with a fake Gemini), run them, and "
         "check that the public app answers.", usage="Structure.")
X[95] = dict(title="Create the tests folder", what="<b>os.makedirs('tests', exist_ok=True)</b> creates the folder the next two "
         "cells write into.", usage="Needed before the %%writefile cells.")
X[96] = dict(title="tests/test_project.py: project unit tests (written with %%writefile)",
    what="Saves pytest tests that check the project against numbers recomputed independently from the raw CSV files.",
    steps=["<b>env</b> fixture: builds one Engine and Assistant for all tests in the module (scope='module', so models are "
           "fitted once). <b>nums</b>: extracts the numbers from an answer text.",
           "Split test: the three splits are disjoint, cover all rows, and every user keeps training data.",
           "Assistant tests: overview numbers match the raw CSV; best NDCG matches the saved results; highest genre matches an "
           "independent calculation; cold-start count; unknown topics are refused; similar movies equal ItemCF neighbours; movie "
           "statistics of Toy Story match the raw CSV; the genre-cluster answer matches the notebook's lift table; it does not "
           "claim models it did not train.",
           "Model tests: fold-in of a known user gives the same prediction as the matrix (np.allclose); What-If with no change is "
           "the identity (overlap 1, all 'same'); changing a rating changes the list; recommendations exclude rated movies and "
           "respect min_count for all four models.",
           "Metric test: an 'oracle' that scores the true relevant movies 1 gets NDCG &gt; 0.99 (proves ranking_metrics is right).",
           "App test: closest_cluster reproduces the k-means labels for every training user."],
    usage="Run in cell 98 and in the repository with python -m pytest -q tests.")
X[97] = dict(title="tests/test_gemini_bot.py: Gemini bot tests (written with %%writefile)",
    what="Saves 12 tests for the chat bot. Gemini is replaced by fake transports, so no API key or network is needed.",
    steps=["<b>fake(reply_text)</b> returns a fixed Gemini-shaped reply (and can record calls); <b>failing</b> raises an error; "
           "<b>_status_transport</b> fails with given HTTP status codes and then answers.",
           "Number extraction and the grounding check (0.195 accepted for 0.1952, 0.31 rejected, small counts allowed).",
           "The facts sheet contains the real best NDCG and 100,836 ratings.",
           "No key -&gt; verified answer; a grounded Gemini reply is used and the request is well formed (key only in the header, "
           "history, verified answer and ratings are sent); invented numbers are rejected; API errors fall back.",
           "Off-topic questions: Gemini's 'not covered' reply passes, invented figures are blocked.",
           "Browser transport in Pyodide (fake XMLHttpRequest), greetings never call Gemini, Arabic intents, retry and fallback "
           "logic for 503/404/400, and a rejected key is flagged."],
    usage="Run in cell 98; protects the bonus chat bot from regressions.")
X[98] = dict(title="Run the unit tests",
    what="<b>!python -m pytest -q tests</b> runs all test files in tests/ from the shell and shows the last 5 lines of the result "
         "(number passed / failed).", usage="Final automatic check that the code written in this notebook is correct.")
X[99] = dict(title="Deployed app check (explanation)",
    what="Explains that the next cell requests the public Hugging Face Space without login and prints the HTTP status; the full "
         "click-through test of the app was done separately.", usage="Structure.")
X[100] = dict(title="Check that the public app is reachable",
    what="Requests the Space URL with urllib (30 s timeout) and prints the HTTP status, the page size and whether it is the "
         "stlite app page. A try/except prints a message instead of crashing if the runtime has no internet.",
    usage="Evidence for the deployment requirement.")

# ---------------- Part 4 ----------------
X[101] = dict(title="Part 4: five insights",
    what="(1) best rating predictor is not the best ranker; (2) damping decides ranking quality; (3) the long tail and light users "
         "are where models fail; (4) audience segments are tendencies, not clean groups; (5) popularity is a strong baseline and "
         "accuracy vs exposure is a trade-off. Each insight cites a number from the cells above.", usage="Conclusions for the report and discussion.")
X[102] = dict(title="Limitations",
    what="Most important first: random (not temporal) split; one split and one seed with 597 test users; small, popularity-skewed "
         "data; ItemCF k not at the validation optimum; offline metrics only; and others.", usage="Honest limits, asked in every discussion.")
X[103] = dict(title="Prioritized future work",
    what="A table: priority, improvement, why, how, and the metric that would prove it (1: temporal split; 2: repeat over seeds "
         "with confidence intervals and a larger ItemCF k grid; and further items such as diversity re-ranking, tags and larger "
         "MovieLens versions).", usage="Covers the 'future work' requirement.")
X[104] = dict(title="Requirement check",
    what="One paragraph mapping every requirement to where it is done in the notebook, and noting that all numbers come from one "
         "run with seed 42.", usage="Checklist for the examiner.")


# ---------------------------------------------------------------------------------------------------------------------
AR = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿‏‎]+(?:[\s؀-ۿ‏‎؟]*[؀-ۿ]+)*")


def code_block(src, max_lines):
    src = AR.sub("[Arabic]", src)
    lines = src.splitlines()
    more = len(lines) - max_lines
    lines = lines[:max_lines]
    out = []
    for ln in lines:
        out += textwrap.wrap(ln, 118, subsequent_indent="      ", drop_whitespace=False, replace_whitespace=False) or [""]
    if more > 0:
        out.append(f"... ({more} more lines, see the notebook)")
    return Preformatted("\n".join(out), code)


def outline(src):
    """For long %%writefile cells: show the defined classes / functions instead of all the code."""
    keep = [l for l in src.splitlines() if re.match(r"\s*(class |def |%%writefile|[A-Z_]{4,}\s*=)", l)]
    return "\n".join(keep)


def header(i, cell, title):
    kind = "CODE" if cell["cell_type"] == "code" else "TEXT"
    col = BLUE if kind == "CODE" else colors.HexColor("#5b6b7d")
    t = Table([[Paragraph(f"Cell {i} &nbsp;&middot;&nbsp; {kind} &nbsp;&middot;&nbsp; {title}", cellh)]], colWidths=[17.4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col), ("TOPPADDING", (0, 0), (-1, -1), 4),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def as_list(x):
    return x if isinstance(x, list) else [x]


PARTS = {0: "Part 0: Setup", 4: "Part 1: Data understanding and EDA", 46: "Part 2: Models, tuning and held-out evaluation",
         72: "Part 3: Clustering and bonus features", 101: "Part 4: Insights, limitations and future work"}


def main():
    nb = json.load(open(NB, encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == len(X), (len(cells), len(X))
    story = [P("AIE323 Project 5: the notebook explained cell by cell", h0),
             P("Movie Recommendation &amp; Audience Mining &middot; MovieLens ml-latest-small &middot; "
               "notebook <b>AIE323_Project5_Full.ipynb</b>", ParagraphStyle("c", parent=body, alignment=TA_CENTER)),
             Spacer(1, 8)]
    n_code = sum(c["cell_type"] == "code" for c in cells)
    story += [P(f"<b>How to read this guide.</b> The notebook has {len(cells)} cells ({n_code} code cells and {len(cells) - n_code} "
                "text cells). They are explained here in the same order, with the same cell numbers (counted from 0, top to bottom). "
                "For every <b>code cell</b> you get: the code (long cells are shortened), <b>What it does</b> step by step, and "
                "<b>How it is used</b>: which later cells, saved files, the web app or the tests depend on it. For every "
                "<b>text cell</b> you get a short summary and its role. Numbers quoted come from the saved run of the notebook "
                "(seed 42)."),
              P("<b>Cells that write files.</b> Cells starting with <font face='Courier'>%%writefile</font> do not run code; they save "
                "the cell as a file (src/recsys.py, src/engine.py, src/assistant.py, src/gemini_bot.py and the two test files). "
                "The notebook then imports those files, and the web app and tests use the very same files. For these long cells the "
                "guide shows the list of classes and functions instead of all the code, and explains each one."),
              P("<b>Data flow in one line.</b> data/ (downloaded in cell 2) -&gt; models and metrics in src/recsys.py (cell 3) -&gt; "
                "EDA figures (Part 1) -&gt; tuning on validation and one test run writing results/test_*.json (Part 2) -&gt; "
                "clusters written to results/cluster_*.csv (Part 3) -&gt; the app engine, assistant and chat bot read data/ and "
                "results/ -&gt; tests check everything."),
              Spacer(1, 6)]
    # contents table
    rows = [["Part", "Cells", "Main content"],
            ["Part 0", "0-3", "Download data, write src/recsys.py (split, matrix, 5 models, metrics)"],
            ["Part 1", "4-45", "EDA: quality checks, 12 analyses with 11 figures, outliers, preparation decisions"],
            ["Part 2", "46-71", "Split and leakage checks, tuning grids, damping, final test, error analysis"],
            ["Part 3", "72-100", "App engine, assistant, Gemini bot, clustering, PCA, What-If, unit tests, app check"],
            ["Part 4", "101-104", "Insights, limitations, future work, requirement check"]]
    t = Table([[Paragraph(c, small) for c in r] for r in rows], colWidths=[2 * cm, 2 * cm, 13.4 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa5b1")), ("BACKGROUND", (0, 0), (-1, 0),
                           colors.HexColor("#e8edf3")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t]

    for i, cell in enumerate(cells):
        if i in PARTS:
            story += [PageBreak(), P(PARTS[i], h1)]
        e = X[i]; src = "".join(cell["source"])
        block = [header(i, cell, e["title"])]
        if cell["cell_type"] == "code":
            if src.startswith("%%writefile") and src.count("\n") > 60:
                block.append(P(f"<i>Long file-writing cell ({src.count(chr(10)) + 1} lines). Outline of what it defines:</i>", small))
                block.append(code_block(outline(src), 60))
            else:
                block.append(code_block(src, 18))
            block.append(P("What it does", lab))
            block.append(P(e["what"]))
            if e.get("steps"):
                block.append(bullets(e["steps"]))
            block.append(P("How it is used", lab))
            u = as_list(e["usage"])
            block.append(bullets(u) if len(u) > 1 else P(u[0]))
        else:
            block.append(Spacer(1, 3))
            block.append(P("<b>What it says:</b> " + e["what"]))
            block.append(P("<b>Role:</b> " + as_list(e["usage"])[0]))
        block.append(Spacer(1, 8))
        story.append(KeepTogether(block[:3]) if len(block) > 3 else KeepTogether(block))
        story += block[3:] if len(block) > 3 else []

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
        c.drawString(2 * cm, 1.2 * cm, "AIE323 Project 5: notebook explained cell by cell")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {d.page}"); c.restoreState()

    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                            title="AIE323 Project 5: notebook explained cell by cell", author="AIE323 Project 5 team")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
