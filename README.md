# NHL Prop Tracker

## Historical Odds Backfill Setup

The historical odds backfill script fetches historical NHL odds from The Odds API.

### Initial Setup

1. **Copy the example environment file**:
   ```bash
   cp .env.example .env
   ```

2. **Edit `.env` and add your Odds API key**:
   - Get your API key from [The Odds API](https://the-odds-api.com/)
   - Open `.env` in a text editor
   - Replace `your_api_key_here` with your actual API key
   - Example:
     ```
     ODDS_API_BASE=https://api.the-odds-api.com/v4
     ODDS_API_KEY=59c3ef4f3850db9172d42f1ad0571ec0
     ```

3. **Run the backfill script**:
   ```bash
   python3 -m src.backfill_odds_history \
     --sport icehockey_nhl \
     --regions us \
     --markets h2h,spreads,totals \
     --start_date 2025-10-01 \
     --end_date 2025-12-22 \
     --snapshot_mode closing \
     --out_csv data/history/odds_history.csv
   ```

**Note**: The `.env` file contains your API key and should never be committed to version control. It's already listed in `.gitignore`.

## Stage 3: Model-Based Edge Detection

Stage 3 compares today's odds against historical baselines to identify potential betting edges.

### Running Stage 3 on macOS

1. **Ensure Stage 2 has been run** (generates `outputs/stage2_discrepancies.csv`)

2. **Run Stage 3 with default historical data** (uses latest `data/history/results_*.csv`):
   ```bash
   ./scripts/run_stage3.sh
   ```

3. **Or specify a specific historical results CSV**:
   ```bash
   ./scripts/run_stage3.sh data/history/odds_history.csv
   ```

The script will:
- Check that Stage 2 output exists
- Use the latest historical results CSV (if not specified)
- Run the Stage 3 model with edge threshold of 0.03
- Generate `outputs/stage3_edges.csv` with detailed edge analysis

### Conditional Baselines (Optional)

Stage 3 supports conditional baselines that use game context (home/away and rest days) for more accurate estimates. See [docs/conditional_baselines_validation.md](docs/conditional_baselines_validation.md) for details.

**Quick validation after running Stage 3:**
```bash
# Validate output structure
python3 scripts/validate_stage3_output.py --csv outputs/stage3_edges.csv

# Compare conditional vs unconditional (run both first)
./scripts/run_stage3_both.sh
python3 scripts/compare_stage3_runs.py \
  --conditional outputs/stage3_edges_conditional.csv \
  --unconditional outputs/stage3_edges_unconditional.csv
```

### Opening Results in Excel

To open `outputs/stage3_edges.csv` in Excel on macOS:

1. **Double-click method**:
   - Open Finder
   - Navigate to `outputs/` folder
   - Double-click `stage3_edges.csv`
   - Excel will open the file (if installed)

2. **From Terminal**:
   ```bash
   open outputs/stage3_edges.csv
   ```

3. **From Excel directly**:
   - Open Excel
   - File → Open
   - Navigate to `outputs/stage3_edges.csv`
   - Select "Text Files" or "All Files" if needed
   - Click Open

### Output Columns

The `stage3_edges.csv` file contains:
- **Date**: Game date
- **NHL Game ID**: Game identifier (if available)
- **Game**: Game matchup (e.g., "Team A @ Team B")
- **Market**: Market type (Moneyline, Spread, Total)
- **Side**: Side of the bet (Home, Away, Over, Under)
- **Line**: Spread line or total line (if applicable)
- **Today Odds**: Current decimal odds
- **Today Implied Prob**: Implied probability from today's odds
- **Baseline Mean Prob**: Historical average implied probability
- **Baseline Std**: Standard deviation of historical probabilities
- **Baseline N**: Number of historical samples
- **Edge**: Difference between today's prob and baseline (today_prob - baseline_mean)
- **Flag**: "EDGE" if abs(edge) >= threshold, empty otherwise
