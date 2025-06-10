import pandas as pd


# This deletes the given indices from the given dataframe and then update the index correspondingly.
# Then the dataframe is saved in a new csv file.
def delete_rows(df, row_indices):
    df = df[~df["Index"].isin(row_indices)].reset_index(drop=True)
    df["Index"] = range(1, len(df) + 1)
    df.to_csv("../../data/csv_files/stt_test/stt_test_server_edited.csv", index=False)
    return df


# Runs delete_rows on the given csv file and deletes the rows with the given indices.
if __name__ == "__main__":
    df = pd.read_csv("../../data/csv_files/stt_test/stt_test_server.csv")
    rows_to_delete = [1, 2, 48]
    delete_rows(df, rows_to_delete)
