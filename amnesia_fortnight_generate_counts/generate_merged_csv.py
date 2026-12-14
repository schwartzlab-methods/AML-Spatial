import os
import re
import fire
import pandas as pd


def get_fov_number(file_path):
    match = re.search(r'FOV_(\d+)', os.path.basename(file_path), re.IGNORECASE)
    return int(match.group(1)) if match else float('inf')


def merge_csv_files(parent_folder, folder_suffix='_hybrid_counts',
                    require_fov=False, common_only=False, add_source=False):
    parent_folder = os.path.abspath(parent_folder)
    print(f"Searching in: {parent_folder}")

    for root, dirs, files in os.walk(parent_folder):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        folder_name = os.path.basename(root)
        if not folder_name.lower().endswith(folder_suffix.lower()):
            continue

        output_name = f'{folder_name}_merged.csv'
        csv_files = [
            os.path.join(root, f) for f in files
            # Ignore hidden and macOS AppleDouble (._*) metadata files
            if not f.startswith('.')
            and f.lower().endswith('.csv')
            and f != output_name
            and not f.lower().endswith('_merged.csv')
            and (not require_fov or 'fov_' in f.lower())
        ]
        if not csv_files:
            print(f"No CSVs matched in {root}")
            continue

        csv_files.sort(key=lambda f: (get_fov_number(f), os.path.basename(f).lower()))

        dfs = []
        for path in csv_files:
            try:
                # skiprows=1 drops the metadata title; line 2 becomes the header
                df = pd.read_csv(path, skiprows=1, encoding='utf-8-sig')
            except pd.errors.EmptyDataError:
                print(f"  Skipping empty file: {os.path.basename(path)}")
                continue
            except UnicodeDecodeError:
                print(f"  Skipping unreadable/non-UTF-8 file: {os.path.basename(path)}")
                continue
            if add_source:
                df.insert(0, 'source_file', os.path.basename(path))
            dfs.append(df)

        if not dfs:
            continue

        # Report any column differences between files
        col_sets = [set(d.columns) for d in dfs]
        common = set.intersection(*col_sets)
        all_cols = set.union(*col_sets)
        if common != all_cols:
            print(f"  Columns differ between files. Not in every file: {sorted(all_cols - common)}")

        merged = pd.concat(
            dfs,
            join='inner' if common_only else 'outer',
            ignore_index=True,
            sort=False,
        )

        output_path = os.path.join(root, output_name)
        merged.to_csv(output_path, index=False)
        print(f"Merged {len(dfs)} files in '{folder_name}' "
              f"({merged.shape[0]} rows, {merged.shape[1]} cols) -> {output_path}")


if __name__ == '__main__':
    fire.Fire(merge_csv_files)