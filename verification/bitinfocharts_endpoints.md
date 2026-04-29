# BitInfoCharts Endpoint Documentation

**Base URL**: `https://bitinfocharts.com/comparison/{metric}-{coin}.html`

**Data format** (embedded in page JS):
```
[new Date("YYYY/MM/DD"), value_or_null]
```
Parser regex: `\[new Date\("(\d{4}/\d{2}/\d{2})"\),(\d[\d.]*|null)\]`

## Metric slugs

| Feature | Slug | Notes |
|---------|------|-------|
| F2 tx volume USD | `sentbyaddress` | USD value sent on-chain daily |
| F5 network growth | `newaddresses` | New addresses per day |
| F1 active addresses (patch) | `activeaddresses` | For assets not on CM Community |

## Coin slugs

| Ticker | BIC slug |
|--------|----------|
| BTC | bitcoin |
| ETH | ethereum |
| LTC | litecoin |
| XRP | ripple |
| DOGE | dogecoin |
| ADA | cardano |
| XLM | stellar |
| BNB | bnb |
| DOT | polkadot |
| SOL | solana |
| AVAX | avalanche |
| LINK | chainlink |
| FIL | filecoin |
| ATOM | cosmos |

**Not on BIC**: SHIB, PEPE, UNI, AAVE, MKR, CRV, LDO, GRT, PAXG, XAUT, DAI

## Rate limiting
Sleep ≥ 2.5s between requests. No auth required. HTML scrape only — no official API.
