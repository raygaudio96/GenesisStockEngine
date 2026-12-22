# Security and privacy

**Reporting a problem:** use "Report a vulnerability" on this repository's Security tab.

**No real data.** The portfolio in the demo, the tests and the evals is invented: the funds,
companies, amounts and rules. Purchased market data and company filings are never committed.

**What guards that**

- `scripts/check_private.py` looks for keys, emails, account numbers, personal paths, private
  links and data files. It runs before every push and again in CI, over the whole history.
- CI has read-only access and holds no secrets.
- Dependencies are locked with hashes in `uv.lock`.

**What guards the service**

- It suggests and never trades. No tool can place an order, and there is no broker connection.
- `/v1/ask` needs an API key of at least 32 characters. Without one configured it stays closed.
- A portfolio sent to `/v1/ask` is used for that question and not stored. Logs and traces keep
  timing, token counts and cost, and none of the content. The model provider still receives the
  question and the tool results.
- `/demo/ask` can only use the invented portfolio. It has hourly and daily limits and a cost cap
  on each question, and it closes when the limits can't be checked.
