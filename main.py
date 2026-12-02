name: Daily Market News Bot

on:
  schedule:
    # 平日 朝 08:15 JST（UTC 日〜木 23:15）
    - cron: '15 23 * * 0-4'
    # 平日 夕方 16:15 JST（UTC 月〜金 07:15）
    - cron: '15 7 * * 1-5'
  workflow_dispatch:

permissions:
  contents: write

jobs:
  run-bot:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install google-genai yfinance feedparser requests

      - name: Run market news bot
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          DISCORD_WEBHOOK_URL: ${{ secrets.DISCORD_WEBHOOK_URL }}
        run: |
          python main.py

      - name: Commit logs, scenario, and playbooks
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add history.json hypotheses.json macro_scenario.json playbooks.json
          git diff --quiet && git diff --staged --quiet || (git commit -m "Update market logs, scenario, and playbooks" && git push)
