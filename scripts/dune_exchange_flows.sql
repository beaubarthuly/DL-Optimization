-- Exchange flow query for 9 ERC-20 tokens: F3 (inflow) and F4 (outflow)
-- Platform: Dune Analytics v2 (DuneSQL / Trino)
-- Assets: SHIB, PEPE, UNI, AAVE, MKR, CRV, LDO, LINK, GRT, DAI
-- Output: (token_symbol, hour, flow_in_usd, flow_out_usd)
-- Coverage: Jan 2020 – May 2026
--
-- SETUP INSTRUCTIONS:
--   1. Go to dune.com → New Query
--   2. Paste this query
--   3. Run → fetch via API: curl -H "x-dune-api-key: $DUNE_API_KEY" "https://api.dune.com/api/v1/query/{id}/results/csv"
--   5. Column names will match what coinmetrics_client.py expects
--
-- REVIEW BEFORE RUNNING (per OPUS guidance):
--   - Verify exchange_wallets list covers top CEX hot wallets for your date range
--   - Confirm no bridge/staking contracts are included (they inflate flow counts)
--   - USD valuation uses prices.usd (Dune's stable reference), NOT on-chain DEX prices

WITH

-- ── Token contracts ────────────────────────────────────────────────────────────
token_contracts AS (
    SELECT symbol, contract_address FROM (VALUES
        ('SHIB', 0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce),
        ('PEPE', 0x6982508145454ce325ddbe47a25d4ec3d2311933),
        ('UNI',  0x1f9840a85d5af5bf1d1762f925bdaddc4201f984),
        ('AAVE', 0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9),
        ('MKR',  0x9f8f72aa9304c8b593d555f12ef6589cc3a579a2),
        ('CRV',  0xd533a949740bb3306d119cc777fa900ba034cd52),
        ('LDO',  0x5a98fcbea516cf06857215779fd812ca3bef1b32),
        ('LINK', 0x514910771af9ca656af840dff83e8264ecf986ca),
        ('GRT',  0xc944e90c64b2c07662a292be6244bdf05cda44a4),
        ('DAI',  0x6b175474e89094c44da98b954eedeac495271d0f)
    ) AS t(symbol, contract_address)
),

-- ── CEX hot wallet addresses ───────────────────────────────────────────────────
-- Sources: Etherscan labels, arkham.intel public labels, manual verification.
-- IMPORTANT: only include actual CEX hot/deposit wallets — NOT bridges, staking,
-- or wrapped token contracts, which would inflate flow numbers spuriously.
exchange_wallets AS (
    SELECT address, exchange_name FROM (VALUES
        -- Binance
        (0x3f5ce5fbfe3e9af3971dd833d26ba9b5c936f0be, 'Binance'),
        (0xd551234ae421e3bcba99a0da6d736074f22192ff, 'Binance'),
        (0x564286362092d8e7936f0549571a803b203aaced, 'Binance'),
        (0x0681d8db095565fe8a346fa0277bffde9c0edbbf, 'Binance'),
        (0xfe9e8709d3215310075d67e3ed32a380ccf451c8, 'Binance'),
        -- Coinbase
        (0x71660c4005ba85c37ccec55d0c4493e66fe775d3, 'Coinbase'),
        (0x503828976d22510aad0201ac7ec88293211d23da, 'Coinbase'),
        (0xddfabcdc4d8ffc6d5beaf154f18b778f892a0740, 'Coinbase'),
        (0x3cd751e6b0078be393132286c442345e5dc49699, 'Coinbase'),
        -- Kraken
        (0x2910543af39aba0cd09dbb2d50200b3e800a63d2, 'Kraken'),
        (0xae2d4617c862309a3d75a0ffb358c7a5009c673f, 'Kraken'),
        (0x43984d578803891dfa9706bdeee6078d80cfc79e, 'Kraken'),
        -- OKX
        (0x6cc5f688a315f3dc28a7781717a9a798a59fda7b, 'OKX'),
        (0x236f9f97e0e62388479bf9e5ba4889e46b0273c3, 'OKX'),
        -- Bitfinex
        (0x1151314c646ce4e0efd76d1af4760ae66a9fe30f, 'Bitfinex'),
        (0x876eabf441b2ee5b5b0554fd502a8e0600950cfa, 'Bitfinex'),
        -- Huobi / HTX
        (0xab5c66752a9e8167967685f1450532fb96d5d24f, 'Huobi'),
        (0x6748f50f686bfbca6fe8ad62b22228b87f31ff2b, 'Huobi'),
        -- Gemini
        (0xd24400ae8bfebb18ca49be86258a3c749cf46853, 'Gemini'),
        -- KuCoin
        (0x2b5634c42055806a59e9107ed44d43c426e99dd3, 'KuCoin'),
        (0xa1d8d972560c2f8144af871db508f0b0b10a3fbf, 'KuCoin'),
        -- Bybit
        (0xf89d7b9c864f589bbf53a82105107622b35eaa40, 'Bybit')
    ) AS t(address, exchange_name)
),

-- ── ERC-20 transfer events in date range ──────────────────────────────────────
raw_transfers AS (
    SELECT
        t.evt_block_time                        AS block_time,
        date_trunc('hour', t.evt_block_time)    AS hour,
        tc.symbol,
        tc.contract_address,
        t."from"                                AS from_address,
        t."to"                                  AS to_address,
        CAST(t.value AS DOUBLE) / 1e18          AS amount_raw  -- assumes 18 decimals
    FROM erc20_ethereum.evt_Transfer t
    INNER JOIN token_contracts tc
        ON t.contract_address = tc.contract_address
    WHERE t.evt_block_time >= TIMESTAMP '2020-01-01'
      AND t.evt_block_time <  TIMESTAMP '2026-05-01'
),

-- ── Tag transfers as inflow / outflow ─────────────────────────────────────────
tagged AS (
    SELECT
        r.hour,
        r.symbol,
        r.amount_raw,
        CASE
            WHEN ex_to.address IS NOT NULL AND ex_from.address IS NULL THEN 'inflow'
            WHEN ex_from.address IS NOT NULL AND ex_to.address IS NULL THEN 'outflow'
            ELSE 'internal'  -- both sides are exchange wallets; skip
        END AS direction
    FROM raw_transfers r
    LEFT JOIN exchange_wallets ex_to   ON r.to_address   = ex_to.address
    LEFT JOIN exchange_wallets ex_from ON r.from_address = ex_from.address
    WHERE NOT (ex_to.address IS NOT NULL AND ex_from.address IS NOT NULL)
),

-- ── USD price join ─────────────────────────────────────────────────────────────
-- Using prices.usd (Dune's stable reference aggregated from CEX data),
-- NOT on-chain DEX prices which spike at volatility events.
hourly_prices AS (
    SELECT
        date_trunc('hour', minute) AS hour,
        symbol,
        AVG(price) AS avg_price_usd
    FROM prices.usd
    WHERE blockchain = 'ethereum'
      AND symbol IN ('SHIB','PEPE','UNI','AAVE','MKR','CRV','LDO','LINK','GRT','DAI')
      AND minute >= TIMESTAMP '2020-01-01'
      AND minute <  TIMESTAMP '2026-05-01'
    GROUP BY 1, 2
),

-- ── Final aggregation ─────────────────────────────────────────────────────────
flows AS (
    SELECT
        t.hour,
        t.symbol,
        SUM(CASE WHEN t.direction = 'inflow'  THEN t.amount_raw * p.avg_price_usd ELSE 0 END) AS flow_in_usd,
        SUM(CASE WHEN t.direction = 'outflow' THEN t.amount_raw * p.avg_price_usd ELSE 0 END) AS flow_out_usd,
        COUNT(*) AS transfer_count
    FROM tagged t
    LEFT JOIN hourly_prices p
        ON t.symbol = p.symbol AND t.hour = p.hour
    WHERE t.direction IN ('inflow', 'outflow')
    GROUP BY 1, 2
)

SELECT
    hour,
    symbol  AS asset,
    flow_in_usd,
    flow_out_usd,
    transfer_count
FROM flows
ORDER BY symbol, hour
