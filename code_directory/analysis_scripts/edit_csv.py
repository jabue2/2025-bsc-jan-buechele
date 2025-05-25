import pandas as pd


# This deletes the given indices from the given dataframe and then update the index correspondingly.
# Then the dataframe is saved in a new csv file.
def delete_rows(df, row_indices):
    df = df[~df["Index"].isin(row_indices)].reset_index(drop=True)
    df["Index"] = range(1, len(df) + 1)
    df.to_csv("../../data/csv_files/test_run2/test_run2_with_conv_his_edited.csv", index=False)
    return df


# Runs delete_rows on the given csv file and deletes the rows with the given indices.
if __name__ == "__main__":
    df = pd.read_csv("../../data/csv_files/test_run2/test_run2_with_conv_his.csv")
    rows_to_delete = [1, 3, 5, 12, 19, 21, 31, 47, 57, 64, 94, 98, 102, 115, 122, 123, 129, 134, 135]
    delete_rows(df, rows_to_delete)
