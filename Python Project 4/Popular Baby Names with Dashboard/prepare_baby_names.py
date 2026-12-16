from string import capwords

import pandas as pd

INPUT_FILE = "Popular_Baby_Names.csv"
OUTPUT_FILE = "baby_names_trend.csv"

# The 2012 rows cut off three of the group names
FULL_ETHNICITY = {
    "ASIAN AND PACI": "ASIAN AND PACIFIC ISLANDER",
    "BLACK NON HISP": "BLACK NON HISPANIC",
    "WHITE NON HISP": "WHITE NON HISPANIC",
}

def main():
    # 1. Load raw data
    df = pd.read_csv(INPUT_FILE)

    # Optional: rename columns to simpler names
    df = df.rename(columns={
        "Year of Birth": "Year",
        "Child's First Name": "FirstName"
    })

    # 2. Clean the rows
    # The raw file repeats every 2011-2014 row 7 or 8 times: keep one copy
    df = df.drop_duplicates()
    # Use one spelling per name and group in every year (2011-2012 names are in capitals)
    df["FirstName"] = df["FirstName"].map(capwords)
    df["Ethnicity"] = df["Ethnicity"].replace(FULL_ETHNICITY)

    # 3. Combine rows that differed only in spelling (same year/gender/ethnicity/name)
    df_agg = (
        df.groupby(["Year", "Gender", "Ethnicity", "FirstName"], as_index=False)
          .agg({"Count": "sum"})   # total babies with that name
    )
    # Rank by count within each year, gender and group, as the city does (equal counts share a rank)
    df_agg["Rank"] = (
        df_agg.groupby(["Year", "Gender", "Ethnicity"])["Count"]
              .rank(method="dense", ascending=False)
              .astype(int)
    )

    # 4. Compute trend vs previous year for each name (within gender+ethnicity)
    df_agg = df_agg.sort_values(["Gender", "Ethnicity", "FirstName", "Year"])
    df_agg["Prev_Count"] = (
        df_agg
        .groupby(["Gender", "Ethnicity", "FirstName"])["Count"]
        .shift(1)
    )
    df_agg["Change"] = df_agg["Count"] - df_agg["Prev_Count"]

    def label_trend(x):
        if pd.isna(x):
            return "New"
        if x > 0:
            return "Rising"
        if x < 0:
            return "Falling"
        return "Stable"

    df_agg["Trend"] = df_agg["Change"].apply(label_trend)

    # 5. Save clean dataset for Looker Studio
    df_agg.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE} with {len(df_agg)} rows.")

if __name__ == "__main__":
    main()