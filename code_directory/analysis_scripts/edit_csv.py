import pandas as pd


# This code can be used to edit a csv file, specifically deleting multiple rows at once and updating the index
# accordingly.

def delete_rows(df, row_indices):
    """
    This deletes the given indices from the given DataFrame and then updates the index correspondingly.
    The DataFrame is then saved in a new csv file.
    :param df: A pandas DataFrame containing the data from a csv file.
    :param row_indices: A list representing the row indices to be removed from the DataFrame.
    :return: The modified DataFrame with specified rows removed and the "Index" column updated
        with sequential values.
    """
    df = df[~df["Index"].isin(row_indices)].reset_index(drop=True)
    df["Index"] = range(1, len(df) + 1)
    df.to_csv("../../data/csv_files/stt_test/stt_test_server_edited.csv", index=False)
    return df


# Runs delete_rows on the given csv file and deletes the rows with the given indices.
if __name__ == "__main__":
    csv_file = pd.read_csv("../../data/csv_files/stt_test/stt_test_server.csv")
    rows_to_delete = [1, 2, 48]
    delete_rows(csv_file, rows_to_delete)
