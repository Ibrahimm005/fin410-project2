# AI agent log

Agent used: Claude (Anthropic), running as Claude Code in a cloud workspace with a shell. The prompts below are copied from our session, in order. Add any other prompts either of us gave (Claude, ChatGPT, Codex) in the same format.

---

## Session 1: proposal (October 21 to 22, 2026)

**Prompt 1.** We pasted the full Canvas page for "Proposal for your second project" (the four questions, the 3 minute pitch, the default P2P lending option).

**Agent asked:** which topic, and solo or group. **Our answer:** "can be anything doesn't have to be this whatever you think is best".

**What the agent produced:** picked the stock prediction topic, wrote a 7 slide PowerPoint with `pptxgenjs`, rendered it to images to check the layout, and fixed alignment problems it found.

**Prompt 2.** "remove the Koya and I have a partner fares Daragmeh"
Agent added Fares to the title and team slides, split roles, and changed "I" to "we".

**Prompt 3.** "what does the last slide mean" / "change it tosomethign esle"
Agent explained the slide, then replaced it with a one slide recap.

**What we kept / changed:** [WRITE: e.g. what you changed on the slides yourselves, what the professor said when approving]

---

## Session 2: final project (December 5, 2026)

**Prompt 4.** We pasted the full Canvas page for "Project 2, Final Submission" (repo contents, repeatability rules, grading).

**Agent asked:** had we started, and how to handle the data (its workspace could not reach Yahoo Finance). **Our answers:** "Nothing yet" and "you takeover and do it".

**What the agent produced:**
- `run_all.py` and everything in `src/`: download with retries, features, target, EDA, gradient boosting tuning on 2015, walk-forward testing 2016 to 2026, backtest with costs, SHAP.
- Full and quick configurations, fixed seeds, relative paths, pinned `requirements.txt`, `.gitignore` for the raw data.
- The ticker list, from the open `datasets/s-and-p-500-companies` repo.
- Because it could not reach Yahoo, it tested the whole pipeline on made up prices with the same shape as a yfinance download. It ran each configuration twice to confirm identical numbers, then deleted the fake data and results. **The real results in `results/` come from our own run.**
- Templates for the README and report, with the facts filled in and the written parts left for us.

**Design choices the agent made (check you can explain each one):**
- Split-adjusted Close instead of Adj Close, so the numbers repeat on a later download.
- Percentile ranks across stocks for each date, since the target is relative to the market.
- One row every 5 trading days so targets do not overlap, plus a one week gap before each test year.
- 10 year yield from Yahoo `^TNX` instead of FRED (one data source, fewer things that can break).
- LSTM (stretch goal in the proposal) not built.

**Prompt 5.** We ran it on a MacBook and pasted the terminal output. XGBoost crashed on import because the Mac was missing the OpenMP library (`libomp.dylib`). The agent replaced XGBoost with scikit-learn's `HistGradientBoostingClassifier` (same histogram boosting method, no system library needed), so the grader can run it with `pip install` only. We also had to install Python 3.13 because the Mac's built in Python was 3.9.

**What we kept / what we fixed by hand:** [WRITE IN YOUR OWN WORDS after running it: anything that broke on your laptop and how you fixed it, settings you changed, parts you rewrote, things you checked by hand]

---

**Prompts 6 to 8.** "delete it for me", "take control and do it", "do everything needed"
We linked the chat to our Mac through the Claude desktop app. The agent deleted the outdated copies of the project in Downloads and unzipped the fixed version. We ran `python run_all.py --quick` and `python run_all.py` ourselves in Terminal (the agent's own shell could not reach Yahoo Finance). Yahoo returned no data for AES and TECH, so the agent added them to an exclusion list in `src/download_data.py` so a rerun uses the same 501 stocks. It then read our results and built the final slides in `slides/`, and filled the numbers and facts into the README.

---

## What we learned about working with an AI coding agent

[WRITE IN YOUR OWN WORDS, a few sentences. Same idea as the report section, can be shorter.]
