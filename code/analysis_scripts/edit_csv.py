import pandas as pd

def delete_row(df, row_index):
    df = df.drop(row_index)
    df = df.reset_index(drop=True)
    df["Index"] = range(1, len(df) + 1)
    df.to_csv("../../data/csv_files/test_run1_no_conv_his_edited.csv", index=False)
    return df

if __name__ == "__main__":
    df = pd.read_csv("../../data/csv_files/test_run1_no_conv_his_edited.csv")
    delete_row(df, 4)  # This deletes the row at DataFrame index 4 (5th row)