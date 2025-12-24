#!/bin/bash
# Test Odds API key configuration
# Usage: ./scripts/test_odds_key.sh

set -e

# Load .env file if it exists
if [ -f .env ]; then
    # Source .env file (simple approach - assumes no spaces in values)
    export $(cat .env | grep -v '^#' | xargs)
fi

# Check if API key is set
if [ -z "$ODDS_API_KEY" ]; then
    echo "ERROR: ODDS_API_KEY is not set. Please create .env file from .env.example and add your API key." >&2
    exit 1
fi

# Set default base URL if not set
ODDS_API_BASE=${ODDS_API_BASE:-https://api.the-odds-api.com}

# Make test request
URL="${ODDS_API_BASE}/v4/sports?apiKey=${ODDS_API_KEY}"

# Get HTTP status line only
STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$URL")

# Print status code
echo "HTTP $STATUS"

# Exit with error if status is not 200
if [ "$STATUS" != "200" ]; then
    exit 1
fi

