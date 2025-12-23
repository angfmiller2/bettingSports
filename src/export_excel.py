import pandas as pd

def export_to_excel(full_rows, flagged_rows, path: str):
    full_df = pd.DataFrame(full_rows)
    flagged_df = pd.DataFrame(flagged_rows)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        full_df.to_excel(writer, sheet_name="Full_Comparison", index=False)
        flagged_df.to_excel(writer, sheet_name="Flagged", index=False)
