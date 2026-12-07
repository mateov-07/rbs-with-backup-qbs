# How Backup Quarterbacks Affect Running Back Production

By: Mateo Villalobos | CSE 163 AB

## Downloads and Installation

### Python and libraries

To run this code, you need Python 3.9 or newer, including these libraries:

- `pandas`
- `matplotlib`
- `seaborn`
- `scipy`

All four of these can be installed at once via the following command:

```
pip install pandas matplotlib seaborn scipy
```

### Data

All data is already included within the repository, so there are no extra files needed to be downloaded. It comes from [nflverse](https://github.com/nflverse/nflverse-data), which is a free,community-maintained collection of NFL data.
To download the data yourself instead, get `games.csv` from the [schedules release](https://github.com/nflverse/nflverse-data/releases/tag/schedules) and `stats_player_week_2021.csv` through `stats_player_week_2025.csv` from the [weekly player stats release](https://github.com/nflverse/nflverse-data/releases/tag/stats_player).

## File Descriptions

`analysis.py`: Loads and combined the schedules and weekly stats, labels each game's QB as the week 1 starter of a backup, finds each team's starting RB, and rates each run defense. Then answers the research questions with paried t-tests and saves their plots.

`eda.py`: Exploratory data analysis used within the EDA section of the report. Prints each table's size, missing data, summary statistics, and category counts, then checks the paired t-test assumptions and creates and saves the EDA plots.

`test.py`: Tests the functions within analysis.py and eda.py using assert statements. Also uses the small CSVs within data/test-data/ and checks the real data to ensure code is working as intended.

## Running the Project

Every file uses paths relative to the repository's root, so run all commands from the root folder. The scripts take about a minute or two to run due to the amount of data being interacted with.

1. Run the research questions.
    ```
    python analysis.py
    ```
    For each research question, it prints their t-test values and savesplot to rq-imgs.

2. Run the EDA
    ```
    python eda.py
    ```
    This prints out the EDA tables and assumption checks, and saves plots to eda-imgs.

3. Run the tests
    ```
    python test.py
    ```
    This prints 'All tests passed!' if every test passes, otherwise gives an error at the failed assert.

General note: Running a script again overwrites the previously saved plot.