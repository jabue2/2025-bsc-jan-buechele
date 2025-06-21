import pandas as pd
import os
import numpy as np


def get_rating(criterion_name):
    """Prompts the user for a rating and validates the input."""
    while True:
        try:
            rating_input = input(f"  - Enter rating for '{criterion_name}' (1-5): ")
            # Allow empty input for NaN
            if not rating_input:
                return np.nan
            rating = int(rating_input)
            if 1 <= rating <= 5:
                return rating
            else:
                print("   [Error] Please enter a number between 1 and 5.")
        except ValueError:
            # Catches cases where input is not a number
            print("   [Error] Invalid input. Please enter a whole number.")


def main():
    """Main function to run the rating program."""

    # --- 1. Manually Define Input CSVs ---
    # IMPORTANT: Replace these with the actual, full paths to your CSV files.
    # Example for Mac/Linux: '/Users/yourname/Documents/project/data1.csv'
    # Example for Windows: 'C:\\Users\\yourname\\Documents\\project\\data1.csv'
    csv_file_paths = [
        '../../data/csv_files/test_run_perf1/test_run_perf1_no_conv_his_edited.csv',
        '../../data/csv_files/test_run_perf1/test_run_perf1_with_conv_his_edited.csv',
        '../../data/csv_files/test_run_perf2/test_run_perf2_no_conv_his_edited.csv',
        '../../data/csv_files/test_run_perf2/test_run_perf2_with_conv_his_edited.csv',
        '../../data/csv_files/test_run_perf3/test_run_perf3_no_conv_his_edited.csv',
        '../../data/csv_files/test_run_perf3/test_run_perf3_with_conv_his_edited.csv'
    ]

    output_file = '../../data/csv_files/response_rating/response_ratings.csv'

    # --- 2. Load and Combine Input CSVs with Error Handling ---
    df_list = []
    for file_path in csv_file_paths:
        try:
            # Check if file exists and is not empty
            if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                df = pd.read_csv(file_path)
                df_list.append(df)
            else:
                print(f"[Warning] Skipped '{file_path}': File is empty or does not exist.")
        except Exception as e:
            print(f"[Warning] Skipped '{file_path}' due to an error: {e}")

    if not df_list:
        print("No valid CSV files were loaded. Please check the paths and file contents in `csv_file_paths`.")
        return

    df_all_responses = pd.concat(df_list, ignore_index=True)

    # --- 3. Load Already Rated Data (to avoid re-rating) ---
    if os.path.exists(output_file):
        df_rated = pd.read_csv(output_file)
        # Create a unique identifier to check for rated entries
        # Using a tuple of Prompt and Response for more robustness
        rated_entries = set(zip(df_rated['Prompt'], df_rated['LLM Response']))
        # Filter out already rated entries
        df_to_rate = df_all_responses[
            ~df_all_responses.apply(lambda x: (x['Prompt'], x['LLM Response']) in rated_entries, axis=1)].copy()
        print(f"Found {len(df_rated)} already rated entries. Skipping them.")
    else:
        df_to_rate = df_all_responses.copy()
        df_rated = pd.DataFrame()  # Ensure df_rated exists

    if df_to_rate.empty:
        print("All entries have been rated. Well done!")
        return

    # --- 4. Randomize and Rate ---
    df_to_rate = df_to_rate.sample(frac=1).reset_index(drop=True)

    print(f"\nStarting rating session. {len(df_to_rate)} entries to go. Type 'quit' at any time to exit.")
    print("-" * 50)

    for index, row in df_to_rate.iterrows():
        print(f"\n--- Rating Entry {len(df_rated) + 1} of {len(df_all_responses)} ---")
        print(f"\n[PROMPT]:\n{row['Prompt']}")
        print(f"\n[LLM RESPONSE]:\n{row['LLM Response']}")

        prompt_check = input("\nPress Enter to rate this entry, or type 'quit' to exit: ")
        if prompt_check.lower() == 'quit':
            break

        # --- 5. Get User Ratings ---
        print("\nPlease provide your ratings on a scale of 1 to 5 (leave blank to skip):")
        sci_accuracy = get_rating("Scientific Accuracy")
        instr_following = get_rating("Instruction Following")
        child_friendliness = get_rating("Child Friendliness")

        ratings = [r for r in [sci_accuracy, instr_following, child_friendliness] if pd.notna(r)]
        if ratings:
            combined_rating = sum(ratings) / len(ratings)
        else:
            combined_rating = np.nan

        print(f"\n  > Combined Rating: {combined_rating:.2f}" if pd.notna(
            combined_rating) else "\n  > Combined Rating: N/A")

        # --- 6. Save the Rated Entry ---
        new_rating_data = {
            'LLM Model': [row['LLM Model']],
            'Prompt': [row['Prompt']],
            'LLM Response': [row['LLM Response']],
            'Scientific Accuracy': [sci_accuracy],
            'Instruction Following': [instr_following],
            'Child Friendliness': [child_friendliness],
            'Combined Rating': [combined_rating]
        }
        df_new = pd.DataFrame(new_rating_data)

        # Append to the output CSV
        df_new.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
        # Add to our in-memory rated dataframe
        df_rated = pd.concat([df_rated, df_new], ignore_index=True)

    print("\n" + "=" * 50)
    print("Rating session finished. Thank you!")
    print(f"All ratings have been saved to '{output_file}'.")


if __name__ == "__main__":
    main()