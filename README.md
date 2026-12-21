# Feature engineering on Amazon reviews with PySpark

This notebook turns raw Amazon review text into features that a machine learning model can use, with Apache Spark. It works from a cleaned set of 592,876 one-star and five-star reviews.

It comes from a four-person group project for the Big Data Analytics module of my MSc in Artificial Intelligence at the University of East London.

## Who did what

- **My work:** tasks 1 to 4 below.
- **Whole team:** loading and cleaning the data, which my tasks depend on.
- **Not included:** my teammates' individual tasks.

## What I built

| Task | What it does | Reviews used |
| --- | --- | --- |
| 1. Text extraction | Finds emails, links, dates, prices, product codes and phone numbers with regular expressions | 10,000 |
| 2. UDF comparison | Runs the same keyword sentiment score as a standard Python UDF and as a Pandas UDF | 50,000 |
| 3. Array and map features | Builds word statistics, sentiment word counts and a text complexity score using Spark's built-in functions | 50,000 |
| 4. Machine learning preparation | Indexes, one-hot encodes and assembles the features into one vector with a Spark ML pipeline | 20,000 |

## Results

- **Text extraction:** 7.42% of reviews mentioned a price, 3.94% a product code and 1.60% a date. Fewer than 1% contained a link, phone number or email address.
- **UDF comparison:** the Pandas UDF took 2.98 seconds and the standard UDF 3.07 seconds, a difference of about 3%. That is from one run, so it isn't strong evidence that either is faster.
- **Machine learning preparation:** each review became a vector of 41 features.

## What I would improve

- **Make the Pandas UDF properly vectorised.** It still scores one review at a time inside each batch, which probably explains the small gain. I would use Pandas string operations and average several runs.
- **Tighten the phone number pattern.** It also matches other 10-digit numbers, such as product IDs in links.
- **Correct the feature count.** One cell works out 39 features, but the real vector has 41. The encoder settings keep an extra slot for unknown values in both category columns.
- **Rescale the complexity score.** It put almost every review in the "High" group, so it doesn't separate reviews well.
- **Leave the rating out of the features** if the model's job is to predict the rating.

## Run it

Open `amazon_reviews_spark.ipynb` in Google Colab and run the cells in order. The first cells install PySpark and download the [dataset from Hugging Face](https://huggingface.co/datasets/canrager/amazon_reviews_mcauley_1and5) (327 MB).

The saved results are from the original coursework run. I removed the sample rows that showed reviewers' email addresses and phone numbers. Running the notebook will show them again, so clear those outputs before sharing it.

**Tools:** Python, PySpark, Spark SQL, Spark MLlib, Pandas
