# Live-trading readiness plan

The bot remains Paper-only until a separate manual decision. The planned review
date is **18 September 2026** (Asia/Ho_Chi_Minh). Nothing in this file or in
`live_preflight.py` enables live trading automatically.

Run the read-only preflight with the project virtual environment:

```powershell
C:\AllDuAn\botchungkhoan\.venv\Scripts\python.exe C:\AllDuAn\botchungkhoan\live_preflight.py
```

Before any live decision, all of these must be true:

1. The preflight reports `live_switch_allowed: true`.
2. Paper evidence is still healthy: at least 300 closed Paper trades, 30 days,
   8 covered symbols, profit factor at least 1.20, recent profit factor at
   least 1.10, Sharpe at least 0.35, and every ML/calibration criterion passes.
3. A human reviews the Paper ledger, risk-guard history, open positions, API
   permissions, leverage, and exchange balances. Credentials are never pasted
   into logs or chat.
4. Stop the Paper bot, confirm no stale `main.py`/arbitrage process remains,
   then make the live configuration change manually and re-run the preflight;
   after 18 September, the preflight can verify either the still-Paper
   configuration or the explicitly acknowledged live configuration.
5. Start only the intended strategy through the dashboard, verify `/api/status`,
   PID ancestry, heartbeat, and the first order/result before continuing.

If any item fails, keep `PAPER_TRADING=true`; do not bypass the readiness gate
or increase risk to force more trades.
