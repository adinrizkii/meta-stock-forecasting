# Data

No data file is stored in this repository. The notebook downloads daily prices for **META** (Meta Platforms, Nasdaq) from Yahoo Finance with `yfinance`:

- Period: 18 May 2012 – 28 Nov 2025
- Field used: adjusted daily close
- Observations: 3,403 prices, 3,402 daily log-returns

Set `DATA_SOURCE = "yfinance"` in the configuration cell (the default). Yahoo Finance data may be revised slightly over time, so a rerun can give marginally different numbers.
