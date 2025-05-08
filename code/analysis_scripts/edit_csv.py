import pandas as pd

def delete_rows(df, row_indices):
    df = df[~df["Index"].isin(row_indices)].reset_index(drop=True)
    df["Index"] = range(1, len(df) + 1)
    df.to_csv("../../data/csv_files/test_run2_no_conv_his_edited.csv", index=False)
    return df

if __name__ == "__main__":
    df = pd.read_csv("../../data/csv_files/test_run2_no_conv_his.csv")
    rows_to_delete = [2, 3, 8, 9, 17, 28, 29, 32, 39, 46, 49, 50, 51, 52, 65, 73, 77, 99, 100, 104, 105, ]
    delete_rows(df, rows_to_delete)