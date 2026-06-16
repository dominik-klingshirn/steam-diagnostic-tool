# `data/`

## Get the dataset

1. Go to the **[Steam Games Dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset)** by Artemiy Ermilov on Kaggle (~44,000 games).
2. Download it and place the CSV in this folder as:

   ```
   data/games_march2025_cleaned.csv
   ```

That exact filename is what [`config.py`](../config.py) (`RAW_DATA_CSV`) and the pipeline expect. If you keep a differently named copy, either rename it or edit that one line in `config.py`.

## What the pipeline reads from it

The shared pipeline ([`../data_pipeline/prepare_data.py`](../data_pipeline/prepare_data.py)) uses these raw columns (others are dropped):

- **Identifiers / target source:** `appid`, `name`, `num_reviews_total`
- **Numeric pre-launch:** `price`, `dlc_count`, `achievements`, `windows`, `mac`, `linux`
- **List / dict fields:** `genres`, `categories`, `developers`, `publishers`, `supported_languages`, `full_audio_languages`, `tags`
- **Text:** `detailed_description`

Everything post-launch (`positive`, `negative`, `peak_ccu`, playtime fields, owner estimates, scores, …) is removed in the first cleaning step to prevent leakage — you don't need to strip anything yourself.

> The `_cleaned` suffix reflects light pre-processing applied to the Kaggle export before this pipeline runs. The pipeline is robust to the raw export's quirks (stringified lists/dicts, empty fields), so the public CSV works directly.
